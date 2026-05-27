#!/usr/bin/env python3

import sys
import os
import re
import json
import subprocess


# ---------------------------------------------------------------------------
# Environment-detection helpers
# ---------------------------------------------------------------------------

def get_rocm_version() -> str:
    """Return the ROCm version string, or 'unknown' if it cannot be determined.

    Resolution order:
    1. Read ``$ROCM_PATH/.info/version`` (falls back to ``/opt/rocm/.info/version``).
    2. Parse the output of ``rocminfo`` for a version line.
    3. Return ``'unknown'``.
    """
    # --- Attempt 1: version file ---
    try:
        rocm_root = os.environ.get("ROCM_PATH", "/opt/rocm")
        version_file = os.path.join(rocm_root, ".info", "version")
        with open(version_file, "r") as fh:
            contents = fh.read().strip()
        if contents:
            return contents
    except OSError:
        pass

    # --- Attempt 2: rocminfo ---
    try:
        result = subprocess.run(
            ["rocminfo"],
            capture_output=True,
            text=True,
            timeout=10,
        )
        for line in result.stdout.splitlines():
            # Match lines such as:
            #   "Runtime Version:         5.4.3"
            #   "ROCm System Management Interface  |  ROCM-SMI version: 1.4.1"
            match = re.search(r"(?:Runtime Version|ROCM-SMI version)[:\s]+(\S+)", line)
            if match:
                return match.group(1)
    except (OSError, subprocess.SubprocessError):
        pass

    return "unknown"


def get_driver_version() -> str:
    """Return the GPU driver (amdgpu) version string, or 'unknown'.

    Resolution order:
    1. Read ``/sys/module/amdgpu/version``.
    2. Parse the output of ``rocm-smi --showdriverversion`` for a version string.
    3. Return ``'unknown'``.
    """
    # --- Attempt 1: kernel module sysfs ---
    try:
        sysfs_root = os.environ.get("SYSFS_ROOT", "/sys")
        sysfs_path = os.path.join(sysfs_root, "module", "amdgpu", "version")
        with open(sysfs_path, "r") as fh:
            contents = fh.read().strip()
        if contents:
            return contents
    except OSError:
        pass

    # --- Attempt 2: rocm-smi ---
    try:
        result = subprocess.run(
            ["rocm-smi", "--showdriverversion"],
            capture_output=True,
            text=True,
            timeout=10,
        )
        # rocm-smi output typically looks like:
        #   "Driver version          : 5.18.13"
        # We look for the first recognisable version token (digits, dots, hyphens).
        match = re.search(r"(\d[\d.\-]+)", result.stdout)
        if match:
            return match.group(1)
    except (OSError, subprocess.SubprocessError):
        pass

    return "unknown"


def print_report(info: dict) -> None:
    """Print a structured environment report to stdout."""
    print(json.dumps(info, indent=2))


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
