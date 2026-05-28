"""
check_env.py - Environment diagnostic script.

Checks Python version, OS details, and key ML dependencies
(PyTorch, CUDA/ROCm) required for the project. Critical failures
are accumulated in the global ERRORS list rather than raising
immediately, so all checks run before the caller decides what to do.
"""

import sys
import os
import platform
import subprocess
import time
import pathlib

# Accumulates critical failure messages across all check functions.
ERRORS = []


def print_section(title):
    """Print a decorated section header to make output easy to scan."""
    width = 60
    bar = "=" * width
    padding = max(0, width - len(title) - 2)
    left = padding // 2
    right = padding - left
    print()
    print(bar)
    print(f"{'=' * left} {title} {'=' * right}")
    print(bar)


def check_python_and_os():
    """Print Python runtime and operating-system information.

    This function is informational only; it never appends to ERRORS.
    """
    print_section("Python & OS")

    print(f"Python version : {sys.version}")
    print(f"Platform       : {platform.platform()}")
    print(f"Machine arch   : {platform.machine()}")
    print(f"Node / hostname: {platform.node()}")

    return None


def check_pytorch():
    """Print PyTorch version and CUDA/ROCm availability.

    Appends to ERRORS if torch cannot be imported or if no CUDA
    device is available at runtime.
    """
    print_section("PyTorch")

    try:
        import torch
    except ImportError as exc:
        msg = f"CRITICAL: torch is not importable – {exc}"
        print(msg)
        ERRORS.append(msg)
        return

    print(f"torch version  : {torch.__version__}")

    # torch.version.cuda is None when PyTorch was built for ROCm.
    cuda_version = torch.version.cuda
    print(f"CUDA version (torch.version.cuda) : {cuda_version}")

    # torch.version.hip does not exist in CUDA builds; guard with getattr.
    hip_version = getattr(torch.version, "hip", None)
    print(f"HIP  version (torch.version.hip)  : {hip_version}")

    cuda_available = torch.cuda.is_available()
    print(f"torch.cuda.is_available()         : {cuda_available}")

    if not cuda_available:
        msg = (
            "CRITICAL: torch.cuda.is_available() returned False – "
            "no CUDA-capable device detected."
        )
        print(msg)
        ERRORS.append(msg)

# --- sections below will be appended ---
