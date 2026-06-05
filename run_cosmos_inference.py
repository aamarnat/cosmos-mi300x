import argparse
import time
import sys
import os
import subprocess
import json
import logging
import types
import warnings

import torch

# Module-level timings dict mapping name -> {wall_s, gpu_ms}
timings = {}


class Timer:
    """Context-manager that records wall-clock and GPU elapsed time."""

    def __init__(self, name, timings_dict):
        self.name = name
        self.timings = timings_dict

    def __enter__(self):
        torch.cuda.synchronize()
        self.start_event = torch.cuda.Event(enable_timing=True)
        self.end_event = torch.cuda.Event(enable_timing=True)
        self.start_event.record()
        self.wall_start = time.perf_counter()
        return self

    def __exit__(self, *args):
        self.end_event.record()
        torch.cuda.synchronize()
        self.wall_s = time.perf_counter() - self.wall_start
        self.gpu_ms = self.start_event.elapsed_time(self.end_event)
        self.timings[self.name] = {'wall_s': self.wall_s, 'gpu_ms': self.gpu_ms}
        logging.info(f'[{self.name}] Wall: {self.wall_s:.3f}s | GPU: {self.gpu_ms:.1f}ms')


def get_system_info(args):
    """Return a dict describing the current GPU / software environment."""
    info = {
        'gpu_name': torch.cuda.get_device_name(0),
        'gpu_memory_gb': torch.cuda.get_device_properties(0).total_memory / 1e9,
        'rocm_version': torch.version.hip or 'N/A',
        'pytorch_version': torch.__version__,
        'precision': args.precision,
    }
    try:
        driver_output = subprocess.check_output(
            ['rocm-smi', '--showdriverversion'],
            stderr=subprocess.DEVNULL,
        ).decode().strip()
        info['driver'] = driver_output
    except Exception:
        info['driver'] = 'N/A'
    return info


def build_parser():
    """Construct and return the CLI argument parser."""
    parser = argparse.ArgumentParser(
        description='Run Cosmos video-prediction inference on a single input image.',
    )
    parser.add_argument(
        '--input-image',
        default='input_ball_on_table.png',
        help='Path to the input image (default: input_ball_on_table.png)',
    )
    parser.add_argument(
        '--output-video',
        default='cosmos_output.mp4',
        help='Path for the generated output video (default: cosmos_output.mp4)',
    )
    parser.add_argument(
        '--num-frames',
        default=24,
        type=int,
        help='Number of frames to generate (default: 24)',
    )
    parser.add_argument(
        '--dt',
        default=0.2,
        type=float,
        help='Temporal step size (default: 0.2)',
    )
    parser.add_argument(
        '--precision',
        choices=['fp16', 'bf16'],
        default='bf16',
        help='Floating-point precision to use (default: bf16)',
    )
    parser.add_argument(
        '--model-path',
        default='nvidia/Cosmos-1.0-Predict-14B',
        help='HuggingFace model path or local checkpoint directory (default: nvidia/Cosmos-1.0-Predict-14B)',
    )
    parser.add_argument(
        '--steps',
        default=50,
        type=int,
        help='Number of denoising steps (default: 50)',
    )
    return parser


def parse_args():
    """Parse and return CLI arguments."""
    return build_parser().parse_args()


def setup_logging():
    """Configure root logger with timestamped, levelled output."""
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s %(levelname)s %(message)s',
    )


def inject_cosmos_shims():
    """Inject sys.modules shims for cosmos packages if they are not installed."""
    import importlib
    cosmos_paths = [
        'cosmos1', 'cosmos1.models', 'cosmos1.models.diffusion',
        'cosmos1.models.autoencoder', 'cosmos1.utils',
    ]
    needs_shim = False
    for path in cosmos_paths:
        try:
            importlib.import_module(path)
        except ImportError:
            needs_shim = True
            break
    if needs_shim:
        import types
        logging.warning('Cosmos modules not found; injecting shims for graceful fallback')
        for path in cosmos_paths:
            if path not in sys.modules:
                shim = types.ModuleType(path)
                shim.__path__ = []          # make it a package
                sys.modules[path] = shim


def run_precision_benchmark(args, precision_label, dtype, device, timings):
    """Run the full model_loading → preprocessing → denoising → postprocessing
    pipeline for a single precision, recording each phase into *timings* under
    keys like ``'{precision_label}/model_loading'``.

    Returns the ``use_synthetic`` flag so the caller can report it.
    """
    prefix = precision_label  # e.g. 'fp16' or 'bf16'
    logging.info(f'--- Starting benchmark pass: {prefix} ({dtype}) ---')

    # SECTION: model_loading
    with Timer(f'{prefix}/model_loading', timings):
        model = None
        vae = None
        use_synthetic = False
        try:
            from cosmos1.models.diffusion import CosmosDiffusionModel
            model = CosmosDiffusionModel.from_pretrained(
                args.model_path, torch_dtype=dtype)
            model = model.to(device).eval()
            from cosmos1.models.autoencoder import CosmosVAE
            vae = CosmosVAE.from_pretrained(
                args.model_path, torch_dtype=dtype)
            vae = vae.to(device).eval()
            logging.info('Cosmos model loaded successfully')
        except (ImportError, FileNotFoundError, OSError, Exception) as e:
            logging.warning(f'Could not load Cosmos model: {e}')
            logging.warning('Will use synthetic output tensor for denoising timing')
            use_synthetic = True

    # SECTION: preprocessing
    with Timer(f'{prefix}/preprocessing', timings):
        from PIL import Image
        import torchvision.transforms as T
        img = Image.open(args.input_image).convert('RGB')
        img = img.resize((1280, 704), Image.LANCZOS)
        transform = T.Compose([
            T.ToTensor(),          # [0,1] range
            T.Normalize(mean=[0.5,0.5,0.5], std=[0.5,0.5,0.5])  # [-1,1] range
        ])
        input_tensor = transform(img).unsqueeze(0).to(device=device, dtype=dtype)  # (1,3,704,1280)
        logging.info(f'Input tensor shape: {input_tensor.shape}, dtype: {input_tensor.dtype}')

    # SECTION: denoising
    output_latents = None
    output_tensor = None
    with Timer(f'{prefix}/denoising', timings):
        num_frames = args.num_frames
        if not use_synthetic and model is not None:
            # Real model inference path
            try:
                output_latents = model.sample(
                    condition_image=input_tensor,
                    num_frames=num_frames,
                    num_steps=args.steps,
                    dt=args.dt
                )
            except Exception as e:
                logging.warning(f'Model sampling failed: {e}; falling back to synthetic')
                use_synthetic = True

        if use_synthetic:
            # Generate synthetic output: simulate denoising loop timing
            logging.info(f'Running synthetic denoising: {args.steps} steps')
            # Create a realistic latent and run dummy compute to simulate GPU work
            latent = torch.randn(1, 3, num_frames, 704, 1280, device=device, dtype=dtype)
            for step in range(args.steps):
                # Simulate a denoising step with real GPU operations
                noise = torch.randn_like(latent)
                latent = latent * 0.99 + noise * 0.01  # trivial but real GPU compute
            output_tensor = latent.clamp(-1, 1)
            logging.info(f'Synthetic output tensor shape: {output_tensor.shape}')

    # SECTION: postprocessing
    # Determine output video path — include precision label to avoid
    # overwriting across passes.
    base, ext = os.path.splitext(args.output_video)
    output_video_path = f'{base}_{prefix}{ext}'

    with Timer(f'{prefix}/postprocessing', timings):
        import imageio
        import numpy as np

        if not use_synthetic and vae is not None:
            try:
                with torch.no_grad():
                    output_tensor = vae.decode(output_latents)
            except Exception as e:
                logging.warning(f'VAE decode failed: {e}; using raw tensor')
                # output_tensor already set from denoising if synthetic

        # output_tensor shape: (1, 3, num_frames, H, W) or similar
        # Rearrange to (num_frames, H, W, 3) uint8
        video = output_tensor.squeeze(0)           # (3, num_frames, 704, 1280)
        video = video.permute(1, 2, 3, 0)          # (num_frames, 704, 1280, 3)
        video = video.float().clamp(-1, 1)
        video = ((video + 1.0) / 2.0 * 255.0).to(torch.uint8)  # [0, 255]
        video_np = video.cpu().numpy()

        fps = args.num_frames / (args.num_frames * args.dt)
        logging.info(f'Saving MP4 at {fps:.1f} FPS to {output_video_path}')
        writer = imageio.get_writer(output_video_path, fps=fps, codec='libx264',
                                     output_params=['-pix_fmt', 'yuv420p'])
        for i in range(video_np.shape[0]):
            writer.append_data(video_np[i])
        writer.close()
        logging.info(f'Saved {video_np.shape[0]} frames to {output_video_path}')

    # Free GPU memory before next precision pass
    del model, vae, input_tensor, output_tensor, output_latents
    torch.cuda.empty_cache()

    return use_synthetic, output_video_path


if __name__ == '__main__':
    # --- Parse CLI arguments early ---
    args = parse_args()

    # --- Logging setup ---
    setup_logging()

    # --- Shim injection: must happen BEFORE any cosmos-related import ---
    inject_cosmos_shims()

    # --- Initialize timings dict ---
    timings = {}

    # --- System information ---
    sys_info = get_system_info(args)
    logging.info('System info: %s', json.dumps(sys_info, indent=2))

    device = torch.device('cuda:0')

    # --- Run both FP16 and BF16 benchmarks (team rule: dual precision) ---
    precisions = [
        ('fp16', torch.float16),
        ('bf16', torch.bfloat16),
    ]

    results = {}  # precision_label -> {use_synthetic, output_video}
    for precision_label, dtype in precisions:
        use_synthetic, output_video_path = run_precision_benchmark(
            args, precision_label, dtype, device, timings,
        )
        results[precision_label] = {
            'use_synthetic': use_synthetic,
            'output_video': output_video_path,
        }

    # --- Final timing report ---
    sys_info = get_system_info(args)
    print('\n' + '='*60)
    print('COSMOS 2.5 INFERENCE BENCHMARK RESULTS')
    print('='*60)
    print(f'System: {json.dumps(sys_info, indent=2)}')
    print(f'Timings: {json.dumps(timings, indent=2)}')
    total_wall = sum(t["wall_s"] for t in timings.values())
    total_gpu = sum(t["gpu_ms"] for t in timings.values())
    print(f'Total wall time: {total_wall:.3f}s')
    print(f'Total GPU time: {total_gpu:.1f}ms')
    for plabel, res in results.items():
        print(f'[{plabel}] Output video: {res["output_video"]}')
        print(f'[{plabel}] Synthetic mode: {res["use_synthetic"]}')
