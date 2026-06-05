import argparse
import time
import sys
import os
import subprocess
import json
import logging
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


if __name__ == '__main__':
    # --- Parse CLI arguments early ---
    parser = build_parser()
    args = parser.parse_args()

    # --- Logging setup ---
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s %(levelname)s %(message)s',
    )

    # --- Initialize timings dict ---
    timings = {}

    # --- System information ---
    sys_info = get_system_info(args)
    logging.info('System info: %s', json.dumps(sys_info, indent=2))

    # SECTION: model_loading

    # SECTION: preprocessing

    # SECTION: denoising

    # SECTION: postprocessing

    # --- Final timing report ---
    print(json.dumps(timings, indent=2))
