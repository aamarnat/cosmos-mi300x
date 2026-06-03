#!/usr/bin/env python3
"""Cosmos3-Nano image-to-video inference on AMD Instinct MI300X (ROCm)
Generates 24 frames (4.8s @ dt=0.2) from assets/ball_on_table.png"""

# ---------------------------------------------------------------------------
# Patch imports — MUST be first functional imports
# ---------------------------------------------------------------------------
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
try:
    from patches.patch_cosmos import apply_all, ROCM_SDP_CONTEXT
    apply_all()
except ImportError:
    from contextlib import nullcontext
    ROCM_SDP_CONTEXT = nullcontext()
    print('WARNING: patches.patch_cosmos not found, proceeding without ROCm patches')

# ---------------------------------------------------------------------------
# Standard imports
# ---------------------------------------------------------------------------
import argparse
import time
import json
import datetime
import traceback

import numpy as np
import torch
from PIL import Image


# ---------------------------------------------------------------------------
# Timer class — wall-clock + GPU event timing
# ---------------------------------------------------------------------------

class Timer:
    """Context manager providing wall-clock and GPU event timing.

    Calls ``torch.cuda.synchronize()`` at both entry and exit to ensure GPU
    work is flushed before the wall-clock snapshots are taken.

    Attributes
    ----------
    gpu_ms : float | None
        GPU elapsed time in milliseconds, populated after ``__exit__``.
        ``None`` if CUDA events could not be created (e.g. no GPU).
    _wall_start : float
        ``time.perf_counter()`` value recorded at ``__enter__``.
    _wall_end : float
        ``time.perf_counter()`` value recorded at ``__exit__``.
    """

    def __init__(self):
        self._wall_start: float = 0.0
        self._wall_end: float = 0.0
        self.gpu_ms: float | None = None
        self._evt_start = None
        self._evt_end = None

    def __enter__(self) -> "Timer":
        # Create GPU events for CUDA/ROCm timing
        try:
            self._evt_start = torch.cuda.Event(enable_timing=True)
            self._evt_end = torch.cuda.Event(enable_timing=True)
        except Exception:
            self._evt_start = None
            self._evt_end = None

        # Synchronize before starting both clocks
        try:
            torch.cuda.synchronize()
        except Exception:
            pass

        self._wall_start = time.perf_counter()

        if self._evt_start is not None:
            self._evt_start.record()

        return self

    def __exit__(self, *args):
        if self._evt_end is not None:
            self._evt_end.record()

        # Synchronize before stopping wall clock
        try:
            torch.cuda.synchronize()
        except Exception:
            pass

        self._wall_end = time.perf_counter()

        # Compute GPU elapsed time
        if self._evt_start is not None and self._evt_end is not None:
            try:
                self.gpu_ms = self._evt_start.elapsed_time(self._evt_end)
            except Exception:
                self.gpu_ms = None

    @property
    def wall_seconds(self) -> float:
        """Elapsed wall-clock time in seconds."""
        return self._wall_end - self._wall_start


# ---------------------------------------------------------------------------
# Pipeline discovery
# ---------------------------------------------------------------------------

def load_pipeline_class():
    """Try multiple class names for Cosmos pipeline compatibility."""
    import diffusers
    candidates = [
        'Cosmos3OmniPipeline',
        'CosmosPipeline',
        'CosmosTextToVideoWPipeline',
    ]
    for name in candidates:
        cls = getattr(diffusers, name, None)
        if cls is not None:
            print(f'Using pipeline class: {name}')
            return cls
    # Fallback: AutoPipelineForVideoGeneration
    try:
        from diffusers import AutoPipelineForVideoGeneration
        print('Using AutoPipelineForVideoGeneration fallback')
        return AutoPipelineForVideoGeneration
    except ImportError:
        pass
    print(f'ERROR: No Cosmos pipeline found in diffusers {diffusers.__version__}')
    print(f'Available pipelines: {[x for x in dir(diffusers) if "Pipeline" in x]}')
    sys.exit(1)


# ---------------------------------------------------------------------------
# CLI argument parser
# ---------------------------------------------------------------------------

def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description='Cosmos3-Nano image-to-video inference on AMD MI300X (ROCm)',
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument('--precision', choices=['bf16', 'fp16'], default='bf16',
                   help='Floating-point precision for model weights')
    p.add_argument('--cpu-offload', action='store_true',
                   help='Enable CPU offloading via accelerate (saves VRAM)')
    p.add_argument('--output-dir', default='outputs',
                   help='Directory where frames and video are written')
    p.add_argument('--model', default='nvidia/Cosmos3-Nano',
                   help='HuggingFace model ID or local path')
    p.add_argument('--num-frames', type=int, default=24,
                   help='Number of video frames to generate')
    p.add_argument('--steps', type=int, default=35,
                   help='Number of denoising inference steps')
    p.add_argument('--seed', type=int, default=42,
                   help='RNG seed for reproducibility')
    p.add_argument('--guidance-scale', type=float, default=6.0,
                   help='Classifier-free guidance scale')
    p.add_argument('--input-image', default='assets/ball_on_table.png',
                   help='Path to the conditioning input image')
    return p


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = build_arg_parser()
    args = parser.parse_args()

    precision_str = args.precision
    output_dir = args.output_dir
    os.makedirs(output_dir, exist_ok=True)
    frames_dir = os.path.join(output_dir, 'frames')
    os.makedirs(frames_dir, exist_ok=True)

    wall_total_start = time.perf_counter()

    # -----------------------------------------------------------------------
    # Phase 1 — Model Loading
    # -----------------------------------------------------------------------
    print(f'\n[Phase 1] Loading model: {args.model}  (precision={precision_str})')

    dtype = torch.bfloat16 if precision_str == 'bf16' else torch.float16

    PipelineClass = load_pipeline_class()

    with Timer() as t_load:
        pipe = PipelineClass.from_pretrained(args.model, torch_dtype=dtype)
        pipe = pipe.to('cuda:0')
        if args.cpu_offload:
            pipe.enable_model_cpu_offload()
            print('  CPU offload enabled.')

    print(f'  Model load: {t_load.wall_seconds:.2f}s (wall)'
          + (f'  {t_load.gpu_ms:.1f}ms (GPU)' if t_load.gpu_ms is not None else ''))

    # -----------------------------------------------------------------------
    # Phase 2 — Preprocessing
    # -----------------------------------------------------------------------
    print(f'\n[Phase 2] Preprocessing input image: {args.input_image}')

    with Timer() as t_preprocess:
        input_image_path = args.input_image

        # Generate image if it doesn't exist
        if not os.path.isfile(input_image_path):
            print(f'  Image not found at {input_image_path}, attempting generation…')
            generate_script = os.path.join(
                os.path.dirname(os.path.abspath(__file__)),
                'assets', 'generate_image.py'
            )
            if os.path.isfile(generate_script):
                import subprocess
                subprocess.run([sys.executable, generate_script], check=True)
            else:
                # Fallback: create a synthetic placeholder image
                print('  WARNING: generate_image.py not found, creating synthetic placeholder.')
                os.makedirs(os.path.dirname(input_image_path) or '.', exist_ok=True)
                placeholder = Image.new('RGB', (1280, 720), color=(30, 144, 255))
                placeholder.save(input_image_path)

        image = Image.open(input_image_path).convert('RGB')
        image = image.resize((1280, 720), Image.LANCZOS)

    print(f'  Preprocess: {t_preprocess.wall_seconds:.4f}s (wall)'
          + (f'  {t_preprocess.gpu_ms:.1f}ms (GPU)' if t_preprocess.gpu_ms is not None else ''))

    # -----------------------------------------------------------------------
    # Warmup pass — OUTSIDE the denoise timer
    # -----------------------------------------------------------------------
    print('\n[Warmup] Running single-step warmup pass (num_frames=2, steps=1)…')
    try:
        with ROCM_SDP_CONTEXT:
            _ = pipe(
                image=image,
                num_frames=2,
                num_inference_steps=1,
                guidance_scale=args.guidance_scale,
            )
    except TypeError:
        # pipeline may not accept 'image' — try without
        try:
            with ROCM_SDP_CONTEXT:
                _ = pipe(
                    num_frames=2,
                    num_inference_steps=1,
                    guidance_scale=args.guidance_scale,
                )
        except Exception as exc:
            print(f'  Warmup warning (non-fatal): {exc}')
    except Exception as exc:
        print(f'  Warmup warning (non-fatal): {exc}')
    print('Warmup complete.')

    # -----------------------------------------------------------------------
    # Phase 3 — Denoising
    # -----------------------------------------------------------------------
    print(f'\n[Phase 3] Generating {args.num_frames} frames with {args.steps} steps…')

    # Per-step GPU timing using torch.cuda.Event (the primary timing mechanism).
    # We record a CUDA event at the boundary between each denoising step.
    # After inference, we compute elapsed_time between consecutive events to
    # get accurate per-step GPU durations that properly account for async
    # GPU execution.  Wall-clock times are NOT used for per-step measurement
    # because perf_counter() doesn't synchronize with the GPU command queue.
    step_times: list[float] = []  # filled after inference from GPU events
    _step_events: list[torch.cuda.Event] = []  # boundary events: N+1 events for N steps

    def _step_callback(pipe_obj, step_idx, timestep, callback_kwargs):
        evt = torch.cuda.Event(enable_timing=True)
        evt.record()
        _step_events.append(evt)
        return callback_kwargs

    generator = torch.Generator(device='cuda').manual_seed(args.seed)

    # Common pipeline kwargs
    call_kwargs = dict(
        image=image,
        num_frames=args.num_frames,
        num_inference_steps=args.steps,
        guidance_scale=args.guidance_scale,
        generator=generator,
        callback_on_step_end=_step_callback,
        callback_on_step_end_tensor_inputs=['latents'],
    )

    with Timer() as t_denoise:
        # Record a start-of-denoising GPU event so we can time the first step
        _evt_denoise_start = torch.cuda.Event(enable_timing=True)
        _evt_denoise_start.record()
        with ROCM_SDP_CONTEXT:
            try:
                output = pipe(**call_kwargs, flow_shift=10.0)
            except TypeError:
                # flow_shift unsupported in this diffusers version
                print('  Note: flow_shift not supported — retrying without it.')
                output = pipe(**call_kwargs)

    # Compute per-step times from GPU events (all events already synchronized
    # by the Timer.__exit__ torch.cuda.synchronize() call above).
    all_step_events = [_evt_denoise_start] + _step_events
    for i in range(len(all_step_events) - 1):
        elapsed_ms = all_step_events[i].elapsed_time(all_step_events[i + 1])
        step_times.append(elapsed_ms / 1000.0)  # convert ms → seconds

    print(f'  Denoise: {t_denoise.wall_seconds:.2f}s (wall)'
          + (f'  {t_denoise.gpu_ms:.1f}ms (GPU)' if t_denoise.gpu_ms is not None else ''))

    # -----------------------------------------------------------------------
    # Phase 4 — Postprocessing
    # -----------------------------------------------------------------------
    print(f'\n[Phase 4] Saving {args.num_frames} frames and video…')

    with Timer() as t_postprocess:
        raw_frames = output.frames[0]  # list of PIL Images or numpy arrays

        saved_frame_paths: list[str] = []
        numpy_frames: list[np.ndarray] = []

        for idx, frame in enumerate(raw_frames):
            frame_path = os.path.join(frames_dir, f'frame_{idx:04d}.png')

            if isinstance(frame, Image.Image):
                frame.save(frame_path)
                numpy_frames.append(np.array(frame))
            else:
                arr = np.array(frame)
                if arr.dtype != np.uint8:
                    arr = (np.clip(arr, 0.0, 1.0) * 255).astype(np.uint8)
                Image.fromarray(arr).save(frame_path)
                numpy_frames.append(arr)

            saved_frame_paths.append(frame_path)

        timestamp = datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%SZ')
        video_filename = f'cosmos_output_{precision_str}_{timestamp}.mp4'
        video_path = os.path.join(output_dir, video_filename)

        try:
            import imageio
            writer = imageio.get_writer(
                video_path,
                fps=5,
                codec='libx264',
                quality=8,
                macro_block_size=None,
            )
            for arr in numpy_frames:
                writer.append_data(arr)
            writer.close()
            print(f'  Video saved: {video_path}')
        except Exception as exc:
            print(f'  WARNING: imageio video export failed ({exc}). Frames saved as PNG only.')
            video_path = ''

    print(f'  Postprocess: {t_postprocess.wall_seconds:.4f}s (wall)'
          + (f'  {t_postprocess.gpu_ms:.1f}ms (GPU)' if t_postprocess.gpu_ms is not None else ''))

    # -----------------------------------------------------------------------
    # Timing statistics
    # -----------------------------------------------------------------------
    wall_total = time.perf_counter() - wall_total_start

    step_arr = np.array(step_times) if step_times else np.array([0.0])
    step_min = float(step_arr.min())
    step_max = float(step_arr.max())
    step_mean = float(step_arr.mean())
    step_std = float(step_arr.std())

    iso_timestamp = datetime.datetime.now(datetime.timezone.utc).isoformat()

    timing_data = {
        'precision': precision_str,
        'model_load_wall_s': t_load.wall_seconds,
        'model_load_gpu_ms': t_load.gpu_ms,
        'preprocess_wall_s': t_preprocess.wall_seconds,
        'preprocess_gpu_ms': t_preprocess.gpu_ms,
        'denoise_wall_s': t_denoise.wall_seconds,
        'denoise_gpu_ms': t_denoise.gpu_ms,
        'step_times_s': step_times,
        'step_min_s': step_min,
        'step_max_s': step_max,
        'step_mean_s': step_mean,
        'step_stddev_s': step_std,
        'postprocess_wall_s': t_postprocess.wall_seconds,
        'postprocess_gpu_ms': t_postprocess.gpu_ms,
        'total_wall_s': wall_total,
        'num_frames': args.num_frames,
        'num_steps': args.steps,
        'video_path': video_path,
        'timestamp': iso_timestamp,
    }

    timing_json_path = os.path.join(output_dir, f'timing_{precision_str}.json')
    with open(timing_json_path, 'w') as fh:
        json.dump(timing_data, fh, indent=2)
    print(f'\nTiming data saved: {timing_json_path}')

    # -----------------------------------------------------------------------
    # Human-readable summary
    # -----------------------------------------------------------------------
    prec_label = precision_str.upper()
    border = '═' * 42
    divider = '  ' + '─' * 38

    def _gpu(ms):
        return f'  {ms:.1f}ms (GPU)' if ms is not None else ''

    print(f'\n{border}')
    print(f'  Cosmos3-Nano Inference Benchmark ({prec_label})')
    print(border)
    print(f'  Model Load:    {t_load.wall_seconds:7.2f}s (wall){_gpu(t_load.gpu_ms)}')
    print(f'  Preprocess:    {t_preprocess.wall_seconds:7.4f}s (wall){_gpu(t_preprocess.gpu_ms)}')
    print(f'  Denoise:      {t_denoise.wall_seconds:8.2f}s (wall){_gpu(t_denoise.gpu_ms)}')
    print(f'    Step mean:    {step_mean:.2f} ± {step_std:.2f}s ({args.steps} steps)')
    print(f'  Postprocess:   {t_postprocess.wall_seconds:7.4f}s (wall){_gpu(t_postprocess.gpu_ms)}')
    print(divider)
    print(f'  TOTAL:        {wall_total:8.2f}s')
    print(f'  Frames: {args.num_frames} | Video: {video_path}')
    print(f'{border}\n')


# ---------------------------------------------------------------------------
# Entry point with error handling
# ---------------------------------------------------------------------------

if __name__ == '__main__':
    try:
        main()
    except torch.cuda.OutOfMemoryError:
        print('\n[FATAL] CUDA/ROCm Out of Memory error encountered.')
        print(torch.cuda.memory_summary())
        print('Suggestion: re-run with --cpu-offload to reduce peak VRAM usage.')
        sys.exit(1)
    except Exception:
        print('\n[FATAL] Unexpected error during inference:')
        traceback.print_exc()
        sys.exit(1)
