"""Inference helper utilities: argument parsing, GPU timing, and I/O."""

import argparse
import json
import os
import time

import torch


def parse_args() -> argparse.Namespace:
    """Parse common CLI arguments for inference scripts."""
    _ckpt_default = os.environ.get("COSMOS_CHECKPOINT", "./checkpoints/")

    parser = argparse.ArgumentParser(
        description="Cosmos inference arguments",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--input-image",
        type=str,
        default=None,
        help="Path to the input image file.",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="outputs/",
        help="Directory where inference outputs will be saved.",
    )
    parser.add_argument(
        "--checkpoint-dir",
        type=str,
        default=_ckpt_default,
        help="Model checkpoint directory ($COSMOS_CHECKPOINT or ./checkpoints/).",
    )
    parser.add_argument(
        "--precision",
        type=str,
        choices=["fp16", "bf16"],
        default="fp16",
        help="Floating-point precision used during inference.",
    )
    return parser.parse_args()


class TimingContext:
    """Context manager that times GPU-inclusive wall-clock durations.

    Usage::
        ctx = TimingContext()
        with ctx:
            run_model()
        print(ctx.elapsed)  # seconds
    """

    def __init__(self) -> None:
        self._start: float = 0.0
        self._elapsed: float = 0.0

    def __enter__(self) -> "TimingContext":
        self._start = time.perf_counter()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> bool:
        torch.cuda.synchronize()          # drain GPU work before stopping clock
        self._elapsed = time.perf_counter() - self._start
        return False                       # propagate exceptions

    @property
    def elapsed(self) -> float:
        """Elapsed time in seconds between __enter__ and __exit__."""
        return self._elapsed


def save_timing(timing_dict: dict, output_path: str) -> None:
    """Write *timing_dict* as formatted JSON to *output_path*.

    Raises ValueError if *output_path* is falsy.
    """
    if not output_path:
        raise ValueError("output_path must be a non-empty string.")
    with open(output_path, "w", encoding="utf-8") as fh:
        json.dump(timing_dict, fh, indent=4)


def ensure_output_dir(path: str) -> None:
    """Create *path* (and parents) if it does not already exist.

    Raises ValueError if *path* is falsy.
    """
    if not path:
        raise ValueError("path must be a non-empty string.")
    os.makedirs(path, exist_ok=True)
