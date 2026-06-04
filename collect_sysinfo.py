"""
collect_sysinfo.py
==================
Standalone, importable Python module that collects system information
(GPU, ROCm, PyTorch, Python, driver) and returns it as a dictionary.

Every hardware query is wrapped in try/except so the module never crashes,
even on a machine without a GPU, ROCm stack, or AMD drivers installed.

Usage
-----
    # As a library
    from collect_sysinfo import collect_system_info
    info = collect_system_info()

    # Standalone
    python collect_sysinfo.py
"""

import json
import os
import subprocess
import sys

try:
    import torch
except ImportError:  # pragma: no cover
    torch = None  # type: ignore[assignment]


# ---------------------------------------------------------------------------
# Private helper functions
# ---------------------------------------------------------------------------

def _gpu_model() -> str:
    """Return the name of the first CUDA/ROCm GPU, or 'N/A'."""
    try:
        return torch.cuda.get_device_name(0)
    except Exception:
        return "N/A"


def _gpu_memory_gb() -> float:
    """Return total GPU memory in GiB (rounded to 1 decimal), or 0.0."""
    try:
        total_bytes = torch.cuda.get_device_properties(0).total_memory
        return round(total_bytes / (1024 ** 3), 1)
    except Exception:
        return 0.0


def _rocm_version() -> str:
    """Return the ROCm version string.

    Strategy:
      1. ``torch.version.hip`` (set when PyTorch is built for ROCm).
      2. Parse the output of ``/opt/rocm/bin/rocminfo`` for a line that
         contains "ROCm" or a version pattern.
      3. Fallback: ``'N/A'``.
    """
    # --- attempt 1: torch.version.hip ---
    try:
        hip = getattr(torch, "version", None) and getattr(torch.version, "hip", None)
        if hip:
            return str(hip)
    except Exception:
        pass

    # --- attempt 2: rocminfo CLI ---
    try:
        output = subprocess.check_output(
            ["/opt/rocm/bin/rocminfo"],
            stderr=subprocess.STDOUT,
            timeout=10,
        ).decode("utf-8", errors="replace")
        for line in output.splitlines():
            if "ROCm" in line or "rocm" in line:
                # Typical line: "ROCm Runtime Version: 5.7.1"
                parts = line.strip().split(":")
                if len(parts) >= 2:
                    return parts[-1].strip()
    except Exception:
        pass

    return "N/A"


def _pytorch_version() -> str:
    """Return ``torch.__version__``, or ``'N/A'``."""
    try:
        return torch.__version__
    except Exception:
        return "N/A"


def _python_version() -> str:
    """Return short Python version string like ``'3.10.12'``."""
    try:
        return sys.version.split()[0]
    except Exception:
        return "N/A"


def _driver_version() -> str:
    """Return the GPU kernel driver version.

    Strategy (tried in order):
      1. Run ``rocm-smi --showdriverversion`` and parse the output for a
         line containing "Driver version" (or similar) to extract the
         version value.
      2. Read ``/sys/module/amdgpu/version``.
      3. Read ``/sys/class/drm/card0/device/uevent`` and look for a
         ``DRIVER=`` line.
      4. Fallback: ``'N/A'``.
    """
    # --- attempt 1: rocm-smi ---
    try:
        output = subprocess.check_output(
            ["rocm-smi", "--showdriverversion"],
            stderr=subprocess.STDOUT,
            timeout=10,
        ).decode("utf-8", errors="replace")
        for line in output.splitlines():
            lowered = line.lower()
            if "driver version" in lowered or "driver" in lowered:
                # Typical formats:
                #   "Driver version: 6.2.4"
                #   "Driver Version:      6.2.4"
                parts = line.split(":")
                if len(parts) >= 2:
                    version_str = parts[-1].strip()
                    if version_str:
                        return version_str
    except Exception:
        pass

    # --- attempt 2: sysfs amdgpu module version ---
    try:
        with open("/sys/module/amdgpu/version", "r") as fh:
            version_str = fh.read().strip()
            if version_str:
                return version_str
    except Exception:
        pass

    # --- attempt 3: drm uevent ---
    try:
        with open("/sys/class/drm/card0/device/uevent", "r") as fh:
            for line in fh:
                if line.startswith("DRIVER="):
                    driver_name = line.strip().split("=", 1)[1]
                    if driver_name:
                        return driver_name
    except Exception:
        pass

    return "N/A"


def _pytorch_rocm_arch() -> str:
    """Return the ``PYTORCH_ROCM_ARCH`` environment variable, or ``'N/A'``."""
    return os.environ.get("PYTORCH_ROCM_ARCH", "N/A")


def _hsa_override_gfx_version() -> str:
    """Return the ``HSA_OVERRIDE_GFX_VERSION`` env var, or ``'N/A'``."""
    return os.environ.get("HSA_OVERRIDE_GFX_VERSION", "N/A")


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def collect_system_info() -> dict:
    """Collect system information and return it as a dictionary.

    Every value is guaranteed to be populated — hardware look-ups that fail
    will return ``'N/A'`` (strings) or ``0.0`` (numeric fields) instead of
    raising an exception.

    Returns
    -------
    dict
        A dictionary with the following keys:
        - gpu_model
        - gpu_memory_gb
        - driver_version
        - rocm_version
        - pytorch_version
        - python_version
        - python_version_full
        - pytorch_rocm_arch
        - hsa_override_gfx_version
    """
    return {
        "gpu_model": _gpu_model(),
        "gpu_memory_gb": _gpu_memory_gb(),
        "driver_version": _driver_version(),
        "rocm_version": _rocm_version(),
        "pytorch_version": _pytorch_version(),
        "python_version": _python_version(),
        "python_version_full": sys.version,
        "pytorch_rocm_arch": _pytorch_rocm_arch(),
        "hsa_override_gfx_version": _hsa_override_gfx_version(),
    }


# ---------------------------------------------------------------------------
# Standalone entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    info = collect_system_info()
    print(json.dumps(info, indent=2))
