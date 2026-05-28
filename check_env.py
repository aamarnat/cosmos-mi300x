"""Check the local environment for Python, OS, and PyTorch configuration."""

import sys
import os
import platform
import subprocess
import time
import pathlib

ERRORS = []


def print_section(title):
    """Print a visually decorated section header."""
    width = max(len(title) + 4, 60)
    border = "=" * width
    print()
    print(border)
    print(f"  {title}")
    print(border)


def check_python_and_os():
    """Print Python interpreter and OS information."""
    print_section("Python & OS Information")
    print(f"Python version  : {sys.version}")
    print(f"Platform        : {platform.platform()}")
    print(f"Machine arch    : {platform.machine()}")
    print(f"Hostname        : {platform.node()}")
    return None


def check_pytorch():
    """Check PyTorch installation, version, and CUDA/ROCm availability."""
    print_section("PyTorch Information")

    try:
        import torch
    except ImportError:
        msg = "CRITICAL: PyTorch is not installed (ImportError on 'import torch')."
        ERRORS.append(msg)
        print(msg)
        return

    print(f"PyTorch version : {torch.__version__}")
    print(f"CUDA version    : {torch.version.cuda}")
    print(f"HIP version     : {getattr(torch.version, 'hip', None)}")
    print(f"CUDA available  : {torch.cuda.is_available()}")

    if not torch.cuda.is_available():
        msg = (
            "CRITICAL: torch.cuda.is_available() returned False — "
            "no usable GPU detected by PyTorch."
        )
        ERRORS.append(msg)


# --- sections below will be appended ---
