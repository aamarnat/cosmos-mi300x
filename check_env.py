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


def check_rocm_version():
    """Check and print the ROCm stack version.

    Tries two methods in order:
    1. Read the version file shipped inside the ROCm installation tree.
    2. Run ``rocminfo`` and parse the first line that mentions 'ROCm'.

    A missing version is treated as informational (not a critical error)
    because the host might not have ROCm installed at all.
    """
    print_section("ROCm Version")

    rocm_path = os.environ.get("ROCM_PATH", "/opt/rocm")

    # --- method 1: version file -----------------------------------------
    version_file = pathlib.Path(rocm_path) / ".info" / "version"
    try:
        contents = version_file.read_text(encoding="utf-8").strip()
        print(f"ROCm version (file) : {contents}")
        return
    except FileNotFoundError:
        print(f"Version file not found: {version_file} — trying rocminfo …")
    except OSError as exc:
        print(f"WARNING: Could not read {version_file}: {exc} — trying rocminfo …")

    # --- method 2: rocminfo output ---------------------------------------
    try:
        result = subprocess.run(
            ["rocminfo"],
            capture_output=True,
            text=True,
        )
        for line in result.stdout.splitlines():
            if "ROCm" in line:
                print(f"ROCm version (rocminfo) : {line.strip()}")
                return
        print("WARNING: rocminfo ran but contained no line mentioning 'ROCm'.")
    except FileNotFoundError:
        print("WARNING: 'rocminfo' executable not found.")
    except OSError as exc:
        print(f"WARNING: Could not run rocminfo: {exc}")


def check_driver_version():
    """Check and print the AMD GPU driver version.

    Tries two methods in order:
    1. Run ``rocm-smi --version`` and print its stdout.
    2. Read the kernel sysfs file ``/sys/module/amdgpu/version``.

    A missing driver version is treated as informational (not a critical
    error) because the host might expose GPU access through other means.
    """
    print_section("AMD GPU Driver Version")

    # --- method 1: rocm-smi ---------------------------------------------
    try:
        result = subprocess.run(
            ["rocm-smi", "--version"],
            capture_output=True,
            text=True,
        )
        if result.returncode == 0:
            print(f"rocm-smi --version output:\n{result.stdout.strip()}")
            return
        print(
            f"WARNING: rocm-smi exited with code {result.returncode} — "
            "falling back to sysfs …"
        )
    except FileNotFoundError:
        print("'rocm-smi' not found — falling back to sysfs …")
    except OSError as exc:
        print(f"WARNING: Could not run rocm-smi: {exc} — falling back to sysfs …")

    # --- method 2: kernel sysfs -----------------------------------------
    sysfs_path = pathlib.Path("/sys/module/amdgpu/version")
    try:
        contents = sysfs_path.read_text(encoding="utf-8").strip()
        print(f"amdgpu kernel module version (sysfs) : {contents}")
        return
    except FileNotFoundError:
        print(f"WARNING: sysfs entry not found: {sysfs_path}")
    except OSError as exc:
        print(f"WARNING: Could not read {sysfs_path}: {exc}")

    print(
        "WARNING: Driver version could not be determined by either "
        "rocm-smi or the amdgpu sysfs entry. This is informational only."
    )
