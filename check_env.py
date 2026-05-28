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

def check_rocm_version():
    """Check and print the ROCm stack version.

    Tries two methods in order:
    1. Read the version file shipped inside the ROCm installation tree.
    2. Run ``rocminfo`` and parse the first line that mentions 'ROCm'.

    This check is informational — it never causes a non-zero exit.
    """
    print_section("ROCm Version")
    try:
        rocm_path = os.environ.get("ROCM_PATH", "/opt/rocm")
        version_file = pathlib.Path(rocm_path) / ".info" / "version"

        # --- method 1: version file -------------------------------------
        if version_file.exists():
            contents = version_file.read_text(encoding="utf-8").strip()
            print(f"[INFO] ROCm version (from file): {contents}")
            return

        # --- method 2: rocminfo output -----------------------------------
        result = subprocess.run(
            ["rocminfo"],
            capture_output=True,
            text=True,
        )
        for line in result.stdout.splitlines():
            if "ROCm" in line:
                print(f"[INFO] ROCm version (from rocminfo): {line.strip()}")
                return

        print("[WARN] Could not determine ROCm version")
    except (OSError, FileNotFoundError, subprocess.SubprocessError):
        print("[WARN] Could not determine ROCm version")


def check_driver_version():
    """Check and print the AMD GPU driver version.

    Tries two methods in order:
    1. Run ``rocm-smi --version`` and print its stdout.
    2. Read the kernel sysfs file ``/sys/module/amdgpu/version``.

    This check is informational — it never causes a non-zero exit.
    """
    print_section("AMD GPU Driver Version")
    try:
        # --- method 1: rocm-smi -----------------------------------------
        try:
            result = subprocess.run(
                ["rocm-smi", "--version"],
                capture_output=True,
                text=True,
            )
            if result.returncode == 0:
                print(
                    f"[INFO] rocm-smi version output:\n{result.stdout.strip()}"
                )
                return
        except FileNotFoundError:
            pass  # fall through to sysfs

        # --- method 2: kernel sysfs -------------------------------------
        sysfs_path = pathlib.Path("/sys/module/amdgpu/version")
        if sysfs_path.exists():
            contents = sysfs_path.read_text(encoding="utf-8").strip()
            print(f"[INFO] amdgpu driver version (from sysfs): {contents}")
            return

        print("[WARN] Could not determine amdgpu driver version")
    except (OSError, FileNotFoundError, subprocess.SubprocessError):
        print("[WARN] Could not determine amdgpu driver version")


def check_gpu_info():
    """Print GPU device name, VRAM, and compute capability (or GFX arch on ROCm)."""
    import torch

    print_section("GPU Information")

    if not torch.cuda.is_available():
        print("[SKIP] No CUDA/ROCm-visible GPU; skipping GPU info.")
        return

    device_name = torch.cuda.get_device_name(0)
    print(f"Device name     : {device_name}")

    props = torch.cuda.get_device_properties(0)
    vram_gib = props.total_memory / (1024 ** 3)
    print(f"VRAM            : {vram_gib:.2f} GiB")

    major, minor = torch.cuda.get_device_capability(0)
    if (major, minor) == (0, 0):
        # ROCm path: capability is not meaningful; try GFX arch instead
        gcn_arch = getattr(props, "gcnArchName", None)
        if gcn_arch:
            print(f"GFX arch        : {gcn_arch}")
        else:
            print("Compute cap     : N/A")
    else:
        print(f"Compute cap     : {major}.{minor}")

    if "MI300X" not in device_name:
        print(
            f"[WARN] GPU '{device_name}' is not MI300X — "
            "results may differ from the reference configuration."
        )


def smoke_test():
    """Run a small matrix-multiply on the GPU and report elapsed time."""
    import torch

    print_section("GPU Smoke Test")

    if not torch.cuda.is_available():
        print("[SKIP] No CUDA/ROCm-visible GPU; skipping smoke test.")
        return

    torch.cuda.synchronize()
    t_start = time.perf_counter()

    a = torch.randn(1024, 1024, device="cuda")
    b = torch.randn(1024, 1024, device="cuda")
    _ = a @ b

    torch.cuda.synchronize()
    t_end = time.perf_counter()

    elapsed_ms = (t_end - t_start) * 1000.0
    print(f"1024×1024 matmul elapsed: {elapsed_ms:.3f} ms")


if __name__ == "__main__":
    check_python_and_os()
    check_pytorch()
    check_rocm_version()
    check_driver_version()
    check_gpu_info()
    smoke_test()

    if ERRORS:
        for err in ERRORS:
            print(f"[CRITICAL] {err}")
        sys.exit(1)

    print("All checks passed.")
    sys.exit(0)
