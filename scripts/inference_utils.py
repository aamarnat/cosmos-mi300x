import argparse
import json
import os
import time
import torch


def ensure_output_dir(path):
    """Create output directory, raising ValueError if path is falsy."""
    if not path:
        raise ValueError("path must not be empty or None")
    os.makedirs(path, exist_ok=True)


def parse_args():
    """Parse command-line arguments for inference."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-image", type=str, default=None)
    parser.add_argument("--output-dir", type=str, default="outputs/")
    parser.add_argument("--checkpoint-dir", type=str, default=os.environ.get("COSMOS_CHECKPOINT", "./checkpoints/"))
    parser.add_argument("--precision", type=str, choices=["fp16", "bf16"], default="fp16")
    return parser.parse_args()


class TimingContext:
    """Context manager that measures elapsed wall-clock time with CUDA sync."""

    def __init__(self):
        self._elapsed = 0.0

    def __enter__(self):
        self._start = time.perf_counter()
        return self

    def __exit__(self, *exc):
        torch.cuda.synchronize()
        self._elapsed = time.perf_counter() - self._start
        return False

    @property
    def elapsed(self):
        return self._elapsed


def save_timing(timing_dict, output_path):
    """Write timing_dict as JSON to output_path. Raise ValueError if empty."""
    if not timing_dict:
        raise ValueError("timing_dict must not be empty")
    with open(output_path, "w") as f:
        json.dump(timing_dict, f, indent=2)
