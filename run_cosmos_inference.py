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
    """Inject sys.modules stubs for known Cosmos module paths.

    Following the sitecustomize pattern recommended by the Architect: when the
    real ``cosmos1`` package is absent we install lightweight ``types.ModuleType``
    stubs so that any downstream ``import cosmos1.*`` (or ``from cosmos1.* import
    …``) inside try/except blocks degrades gracefully rather than raising an
    uncaught ImportError at the module-parse stage.

    The shims expose no real functionality – every attribute access returns
    ``None`` via ``__getattr__`` – which is sufficient for the surrounding
    try/except guards in the model-loading section to catch the failure and
    switch to synthetic-output mode.
    """
    # Known cosmos module paths that may be imported during model loading.
    _COSMOS_SHIM_PATHS = [
        'cosmos1',
        'cosmos1.models',
        'cosmos1.models.diffusion',
        'cosmos1.models.autoencoder',
        'cosmos1.utils',
    ]

    # Fast path: if the top-level package is already importable (real install
    # present), there is nothing to do.
    try:
        import importlib
        importlib.import_module('cosmos1')
        # Real package found – no shims needed.
        return
    except ImportError:
        pass

    logging.warning('Cosmos modules not found; injecting shims for graceful fallback')

    def _make_shim(name):
        """Return a ModuleType stub whose attribute lookups always yield None."""
        mod = types.ModuleType(name)
        mod.__package__ = name.rsplit('.', 1)[0] if '.' in name else name
        mod.__spec__ = None

        # Any attribute that callers try to import from this stub returns None.
        def _getattr(attr):
            return None

        mod.__getattr__ = _getattr
        return mod

    for path in _COSMOS_SHIM_PATHS:
        if path not in sys.modules:
            sys.modules[path] = _make_shim(path)

    # Wire child modules onto their parent stubs so that
    # ``from cosmos1.models.diffusion import Foo`` resolves correctly.
    for path in _COSMOS_SHIM_PATHS:
        if '.' in path:
            parent_path, child_name = path.rsplit('.', 1)
            parent_mod = sys.modules.get(parent_path)
            if parent_mod is not None and not hasattr(parent_mod, child_name):
                setattr(parent_mod, child_name, sys.modules[path])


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

    # SECTION: model_loading
    with Timer('model_loading', timings):
        dtype = torch.float16 if args.precision == 'fp16' else torch.bfloat16
        device = torch.device('cuda:0')
        model = None
        vae = None
        use_synthetic = False
        try:
            # Attempt real Cosmos model loading.
            from cosmos1.models.diffusion import CosmosDiffusionModel  # noqa: PLC0415
            model = CosmosDiffusionModel.from_pretrained(args.model_path, torch_dtype=dtype)
            model = model.to(device).eval()
            # Attempt VAE loading similarly.
            from cosmos1.models.autoencoder import CosmosVAE  # noqa: PLC0415
            vae = CosmosVAE.from_pretrained(args.model_path, torch_dtype=dtype)
            vae = vae.to(device).eval()
            logging.info('Cosmos model loaded successfully')
        except (ImportError, FileNotFoundError, OSError, Exception) as e:
            logging.warning(f'Could not load Cosmos model: {e}')
            logging.warning('Will use synthetic output tensor for denoising timing')
            use_synthetic = True

    # SECTION: preprocessing

    # SECTION: denoising

    # SECTION: postprocessing

    # --- Final timing report ---
    print(json.dumps(timings, indent=2))
