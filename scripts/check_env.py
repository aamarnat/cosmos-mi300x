#!/usr/bin/env python3

import sys
import os
import subprocess
import re


# ---------------------------------------------------------------------------
# Stub helpers — will be fully implemented in the next subtask
# ---------------------------------------------------------------------------

def get_rocm_version() -> str:
    """Return the ROCm version string, or 'unknown' if it cannot be determined."""
    return "unknown"


def get_driver_version() -> str:
    """Return the GPU driver version string, or 'unknown' if it cannot be determined."""
    return "unknown"


def print_report(info: dict) -> None:
    """Print a structured environment report to stdout."""
    print("[placeholder] print_report not yet implemented — info collected:", info)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    # --- PyTorch availability check ---
    try:
        import torch
    except ImportError:
        print("ERROR: PyTorch is not installed", file=sys.stderr)
        sys.exit(1)

    # --- AMD GPU / CUDA availability check ---
    if not torch.cuda.is_available():
        print(
            "ERROR: No AMD GPU detected (torch.cuda.is_available() is False)",
            file=sys.stderr,
        )
        sys.exit(1)

    # --- ROCm / HIP build check ---
    if not torch.version.hip:
        print(
            "ERROR: PyTorch is not built with ROCm (torch.version.hip is None)",
            file=sys.stderr,
        )
        sys.exit(1)

    # --- Collect environment information ---
    info = {}

    info["gpu_name"] = torch.cuda.get_device_name(0)
    info["gpu_count"] = torch.cuda.device_count()

    vram_bytes = torch.cuda.get_device_properties(0).total_memory
    info["vram_gb"] = round(vram_bytes / (1024 ** 3), 1)

    info["pytorch_version"] = torch.__version__

    # ROCm PyTorch surfaces the HIP version through torch.version.cuda
    info["hip_runtime"] = torch.version.cuda or "unknown"

    info["rocm_version"] = get_rocm_version()
    info["driver_version"] = get_driver_version()

    # --- Output ---
    print_report(info)

    sys.exit(0)


if __name__ == "__main__":
    main()
