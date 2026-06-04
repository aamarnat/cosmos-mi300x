"""
collect_sysinfo.py
------------------
Standalone, importable module that collects system information relevant to
ROCm / PyTorch GPU environments and returns it as a plain dictionary.

All hardware queries are wrapped in try/except so the module is safe to
import on any system — with or without a GPU or ROCm installation.

Usage as a library:
    from collect_sysinfo import collect_system_info
    info = collect_system_info()

Usage from the command line:
    python collect_sysinfo.py
"""

import json
import os
import subprocess
import sys

import torch


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _gpu_model() -> str:
    """Return the name of CUDA/ROCm device 0, or 'N/A'."""
    try:
        return torch.cuda.get_device_name(0)
    except Exception:
        return "N/A"


def _gpu_memory_gb() -> float:
    """Return total GPU memory in GiB (1 decimal place), or 0.0."""
    try:
        total = torch.cuda.get_device_properties(0).total_memory
        return round(total / (1024 ** 3), 1)
    except Exception:
        return 0.0


def _rocm_version() -> str:
    """
    Attempt to determine the ROCm version using (in order):
      1. torch.version.hip  (set when PyTorch was built against ROCm)
      2. Parsing the output of ``/opt/rocm/bin/rocminfo``
      3. Fallback: 'N/A'
    """
    # --- strategy 1: torch.version.hip ---
    try:
        hip_ver = torch.version.hip  # type: ignore[attr-defined]
        if hip_ver:
            return hip_ver.strip()
    except Exception:
        pass

    # --- strategy 2: rocminfo ---
    try:
        result = subprocess.run(
            ["/opt/rocm/bin/rocminfo"],
            capture_output=True,
            text=True,
            timeout=10,
        )
        for line in result.stdout.splitlines():
            # rocminfo prints lines like:  ROCk module version:  6.3.0
            if "ROCk module version" in line or "ROCm version" in line.lower():
                parts = line.split(":")
                if len(parts) >= 2:
                    return parts[-1].strip()
    except Exception:
        pass

    return "N/A"


def _pytorch_version() -> str:
    """Return the PyTorch version string."""
    try:
        return torch.__version__
    except Exception:
        return "N/A"


def _python_version() -> dict:
    """
    Return both the short version string (e.g. '3.12.3') and the full
    sys.version string (which includes build metadata).
    """
    try:
        short = sys.version.split()[0]
        full = sys.version
        return {"short": short, "full": full}
    except Exception:
        return {"short": "N/A", "full": "N/A"}


def _driver_version() -> str:
    """
    Attempt to determine the GPU driver version using (in order):
      1. ``rocm-smi --showdriverversion``
      2. Reading /sys/class/drm/card0/device/vendor (vendor id, not version,
         but useful as a last-resort signal)
      3. Fallback: 'N/A'
    """
    # --- strategy 1: rocm-smi ---
    try:
        result = subprocess.run(
            ["rocm-smi", "--showdriverversion"],
            capture_output=True,
            text=True,
            timeout=10,
        )
        for line in result.stdout.splitlines():
            # Typical output line: "Driver version: 6.7.8"  or
            #                      "HSA Driver Version: ..."
            lower = line.lower()
            if "driver version" in lower or "driver:" in lower:
                parts = line.split(":")
                if len(parts) >= 2:
                    value = parts[-1].strip()
                    if value:
                        return value
    except Exception:
        pass

    # --- strategy 2: sysfs vendor file (last resort) ---
    try:
        vendor_path = "/sys/class/drm/card0/device/vendor"
        with open(vendor_path, "r") as fh:
            return fh.read().strip()
    except Exception:
        pass

    return "N/A"


def _pytorch_rocm_arch() -> str:
    """Return PYTORCH_ROCM_ARCH env var, or 'N/A'."""
    return os.environ.get("PYTORCH_ROCM_ARCH", "N/A")


def _hsa_override_gfx_version() -> str:
    """Return HSA_OVERRIDE_GFX_VERSION env var, or 'N/A'."""
    return os.environ.get("HSA_OVERRIDE_GFX_VERSION", "N/A")


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def collect_system_info() -> dict:
    """
    Collect system / hardware information and return it as a dictionary.

    Keys
    ----
    gpu_model               : str   — device name from torch.cuda
    gpu_memory_gb           : float — total GPU memory in GiB (1 dp)
    rocm_version            : str   — ROCm / HIP version
    pytorch_version         : str   — torch.__version__
    python_version          : str   — short form, e.g. '3.12.3'
    python_version_full     : str   — full sys.version string
    driver_version          : str   — GPU kernel driver version
    pytorch_rocm_arch       : str   — PYTORCH_ROCM_ARCH env var
    hsa_override_gfx_version: str   — HSA_OVERRIDE_GFX_VERSION env var
    """
    py = _python_version()

    return {
        "gpu_model": _gpu_model(),
        "gpu_memory_gb": _gpu_memory_gb(),
        "rocm_version": _rocm_version(),
        "pytorch_version": _pytorch_version(),
        "python_version": py["short"],
        "python_version_full": py["full"],
        "driver_version": _driver_version(),
        "pytorch_rocm_arch": _pytorch_rocm_arch(),
        "hsa_override_gfx_version": _hsa_override_gfx_version(),
    }


# ---------------------------------------------------------------------------
# CLI entry-point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    info = collect_system_info()
    print(json.dumps(info, indent=2))
