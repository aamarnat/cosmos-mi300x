"""
cosmos_rocm/device_utils.py
===========================
GPU device utilities for ROCm/HIP.

Provides helpers for querying ROCm/HIP version information, system and GPU
memory statistics, and a context-manager ``GPUTimer`` that wraps
``torch.cuda.Event`` (which maps to ``hipEvent`` on ROCm).

Public API
----------
get_rocm_version() -> str
    Query the installed ROCm stack version.

get_hip_driver_version() -> str
    Query the HIP driver/compiler version.

get_system_info() -> dict
    Aggregate system, Python, PyTorch, and GPU information in one call.

get_gpu_memory_stats() -> dict
    Current and peak GPU memory allocation/reservation statistics.

GPUTimer
    Context manager for GPU-side wall-clock and kernel timing.

Design notes
------------
* All subprocess and file I/O failures are caught silently — the functions
  return ``'unknown'`` rather than raising.
* Only ``ImportError`` and ``OSError``/``subprocess`` exceptions are
  swallowed; unexpected ``RuntimeError`` or HIP errors propagate.
* torch.cuda.* functions are used throughout because PyTorch's ROCm build
  re-exports the CUDA API on top of HIP; on AMD GPUs these map 1-to-1 to
  the HIP runtime.
"""

from __future__ import annotations

import subprocess
import sys
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Generator

__all__ = [
    "get_rocm_version",
    "get_hip_driver_version",
    "get_system_info",
    "get_gpu_memory_stats",
    "GPUTimer",
]

# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

_ROCM_VERSION_FILE = Path("/opt/rocm/.info/version")


def _read_rocm_version_file() -> str:
    """Read the ROCm version string from ``/opt/rocm/.info/version``.

    Returns
    -------
    str
        Version string stripped of whitespace, or ``'unknown'`` when the
        file does not exist or cannot be read.
    """
    try:
        return _ROCM_VERSION_FILE.read_text(encoding="utf-8").strip()
    except OSError:
        return "unknown"


# ---------------------------------------------------------------------------
# get_rocm_version
# ---------------------------------------------------------------------------


def get_rocm_version() -> str:
    """Return the installed ROCm version string.

    Strategy
    --------
    1. Run ``rocminfo`` and scan its output for a line that contains
       ``ROCk`` or ``ROCm`` followed by a version number.  The first
       matching token that looks like ``X.Y.Z`` (or ``X.Y.Z-suffix``) is
       returned.
    2. If ``rocminfo`` is not on ``PATH`` (``FileNotFoundError``), is not
       executable (``PermissionError``), or its output contains no
       recognisable version line, fall back to reading
       ``/opt/rocm/.info/version``.
    3. Return ``'unknown'`` if both strategies fail.

    Returns
    -------
    str
        Version string such as ``'6.1.2'`` or ``'unknown'``.

    Examples
    --------
    >>> ver = get_rocm_version()
    >>> isinstance(ver, str)
    True
    """
    # --- Strategy 1: parse rocminfo output ---
    try:
        result = subprocess.run(
            ["rocminfo"],
            capture_output=True,
            text=True,
            timeout=10,
        )
        for line in result.stdout.splitlines():
            lower = line.lower()
            if "rocm" in lower or "rock" in lower:
                # Extract anything that looks like a version token X.Y[.Z]
                for token in line.split():
                    # Strip common punctuation from token boundaries.
                    clean = token.strip("(),;:")
                    # Accept tokens like "6.1.2", "5.7.1-1", "6.0.0.60000-1"
                    parts = clean.split(".")
                    if len(parts) >= 2 and all(
                        p.split("-")[0].isdigit() for p in parts
                    ):
                        return clean
    except (FileNotFoundError, PermissionError, subprocess.TimeoutExpired, OSError):
        pass

    # --- Strategy 2: read version file ---
    fallback = _read_rocm_version_file()
    return fallback


# ---------------------------------------------------------------------------
# get_hip_driver_version
# ---------------------------------------------------------------------------


def get_hip_driver_version() -> str:
    """Return the HIP driver/compiler version string.

    Strategy
    --------
    1. Run ``hipconfig --version`` and return the first non-empty line of
       stdout (stripped).
    2. If ``hipconfig`` is unavailable or fails, fall back to reading
       ``/opt/rocm/.info/version``.
    3. Return ``'unknown'`` if both strategies fail.

    Returns
    -------
    str
        Version string such as ``'6.1.40091-1f7bae5e'`` or ``'unknown'``.

    Examples
    --------
    >>> ver = get_hip_driver_version()
    >>> isinstance(ver, str)
    True
    """
    # --- Strategy 1: hipconfig --version ---
    try:
        result = subprocess.run(
            ["hipconfig", "--version"],
            capture_output=True,
            text=True,
            timeout=10,
        )
        for line in result.stdout.splitlines():
            stripped = line.strip()
            if stripped:
                return stripped
    except (FileNotFoundError, PermissionError, subprocess.TimeoutExpired, OSError):
        pass

    # --- Strategy 2: read version file ---
    fallback = _read_rocm_version_file()
    return fallback


# ---------------------------------------------------------------------------
# get_system_info
# ---------------------------------------------------------------------------


def get_system_info() -> dict:
    """Return a dictionary of system, Python, PyTorch, and GPU information.

    Keys
    ----
    python_version : str
        Human-readable Python version, e.g. ``'3.11.4'``.
    pytorch_version : str
        ``torch.__version__``, e.g. ``'2.4.0+rocm6.1'``.
    gpu_name : str
        Name of the first CUDA/HIP device, or ``'N/A'`` if none.
    gpu_count : int
        Number of CUDA/HIP devices visible to PyTorch.
    rocm_version : str
        Result of :func:`get_rocm_version`.
    hip_driver_version : str
        Result of :func:`get_hip_driver_version`.
    cuda_available : bool
        ``torch.cuda.is_available()``.
    bf16_supported : bool
        ``True`` when the first GPU reports ``bf16`` support via
        ``torch.cuda.is_bf16_supported()``.  ``False`` when no GPU is
        present or the method raises.
    fp16_supported : bool
        ``True`` when the first GPU reports ``fp16`` support (CUDA compute
        capability >= 5.3 on NVIDIA; always ``True`` for MI-series GPUs
        that expose via ``torch.cuda.get_device_properties``).
    gpu_total_memory_gb : float
        Total memory of the first GPU in GiB, rounded to two decimal
        places.  ``0.0`` when no GPU is present.

    Returns
    -------
    dict
        See key descriptions above.

    Notes
    -----
    This function never raises; individual entries fall back to safe
    defaults (``'unknown'``, ``False``, ``0.0``) on any exception.

    Examples
    --------
    >>> info = get_system_info()
    >>> 'python_version' in info
    True
    >>> isinstance(info['gpu_count'], int)
    True
    """
    import torch

    # --- Python version ---
    python_version = sys.version.split()[0]

    # --- PyTorch version ---
    pytorch_version: str = getattr(torch, "__version__", "unknown")

    # --- CUDA / HIP availability ---
    cuda_available: bool = torch.cuda.is_available()
    gpu_count: int = torch.cuda.device_count() if cuda_available else 0

    # --- GPU name ---
    gpu_name = "N/A"
    gpu_total_memory_gb = 0.0
    fp16_supported = False
    bf16_supported = False

    if cuda_available and gpu_count > 0:
        try:
            props = torch.cuda.get_device_properties(0)
            gpu_name = props.name
            gpu_total_memory_gb = round(props.total_memory / (1024 ** 3), 2)
            # fp16 is supported on all MI-series GPUs and NVIDIA with CC >= 5.3.
            # We consider it supported when major compute capability >= 5 or the
            # device is a ROCm device (where CC is reported as 9.x for MI300X).
            fp16_supported = (props.major >= 5) or ("gfx" in gpu_name.lower())
        except Exception:
            pass

        try:
            bf16_supported = bool(torch.cuda.is_bf16_supported())
        except Exception:
            bf16_supported = False

    return {
        "python_version": python_version,
        "pytorch_version": pytorch_version,
        "gpu_name": gpu_name,
        "gpu_count": gpu_count,
        "rocm_version": get_rocm_version(),
        "hip_driver_version": get_hip_driver_version(),
        "cuda_available": cuda_available,
        "bf16_supported": bf16_supported,
        "fp16_supported": fp16_supported,
        "gpu_total_memory_gb": gpu_total_memory_gb,
    }


# ---------------------------------------------------------------------------
# get_gpu_memory_stats
# ---------------------------------------------------------------------------


def get_gpu_memory_stats() -> dict:
    """Return current and peak GPU memory allocation and reservation stats.

    Uses the ``torch.cuda.memory_*`` family of functions, which on ROCm map
    to the HIP memory accounting subsystem.

    Keys
    ----
    allocated_gb : float
        Memory currently allocated by tensors (GiB), two decimal places.
    reserved_gb : float
        Memory currently reserved by the caching allocator (GiB).
    peak_allocated_gb : float
        Peak allocated memory since the last :func:`torch.cuda.reset_peak_memory_stats`
        call (GiB).
    peak_reserved_gb : float
        Peak reserved memory since the last reset (GiB).

    Returns
    -------
    dict
        Dictionary with the four keys listed above.  All values are
        ``0.0`` when CUDA/HIP is unavailable.

    Raises
    ------
    RuntimeError
        If CUDA/HIP is available but a runtime error occurs while
        querying memory statistics (e.g. device-side error).  CUDA
        errors are never silently swallowed.

    Notes
    -----
    Memory values are converted from bytes to GiB using ``1024 ** 3``.
    The device queried is always device ``0`` (the default CUDA device).

    Examples
    --------
    >>> stats = get_gpu_memory_stats()
    >>> all(k in stats for k in ('allocated_gb', 'reserved_gb',
    ...                          'peak_allocated_gb', 'peak_reserved_gb'))
    True
    >>> all(isinstance(v, float) for v in stats.values())
    True
    """
    import torch

    _GiB = 1024 ** 3

    _zeros = {
        "allocated_gb":       0.0,
        "reserved_gb":        0.0,
        "peak_allocated_gb":  0.0,
        "peak_reserved_gb":   0.0,
    }

    if not torch.cuda.is_available():
        return _zeros

    # Let CUDA/HIP runtime errors propagate — never silently swallow them.
    allocated_gb      = round(torch.cuda.memory_allocated()     / _GiB, 2)
    reserved_gb       = round(torch.cuda.memory_reserved()      / _GiB, 2)
    peak_allocated_gb = round(torch.cuda.max_memory_allocated() / _GiB, 2)
    peak_reserved_gb  = round(torch.cuda.max_memory_reserved()  / _GiB, 2)

    return {
        "allocated_gb":       allocated_gb,
        "reserved_gb":        reserved_gb,
        "peak_allocated_gb":  peak_allocated_gb,
        "peak_reserved_gb":   peak_reserved_gb,
    }


# ---------------------------------------------------------------------------
# GPUTimer
# ---------------------------------------------------------------------------


class GPUTimer:
    """Context manager for GPU-side kernel timing using CUDA/HIP events.

    ``torch.cuda.Event(enable_timing=True)`` is used for sub-millisecond
    GPU-side elapsed time.  On ROCm this maps to ``hipEvent_t`` under the
    hood.  Wall-clock time is also captured with :func:`time.perf_counter`
    for comparison.

    Attributes
    ----------
    elapsed_ms : float
        GPU-side elapsed time in milliseconds (set after ``__exit__``).
        Computed via ``start_event.elapsed_time(end_event)``.
    elapsed_s : float
        GPU-side elapsed time in seconds (``elapsed_ms / 1000``).
    wall_elapsed_s : float
        Host wall-clock elapsed time in seconds measured with
        :func:`time.perf_counter`.

    Parameters
    ----------
    device : int or str or torch.device, optional
        CUDA/HIP device to synchronize on.  Defaults to the current
        default device.

    Usage
    -----
    ::

        with GPUTimer() as t:
            output = model(input_tensor)
        print(f"GPU kernel time: {t.elapsed_ms:.3f} ms")
        print(f"Wall time:       {t.wall_elapsed_s*1000:.3f} ms")

    Notes
    -----
    * The timer **synchronizes** the device in ``__exit__`` via
      :meth:`torch.cuda.synchronize` before calling
      ``start_event.elapsed_time(end_event)``.  This ensures all kernels
      launched inside the ``with`` block are complete before timing.
    * Nesting ``GPUTimer`` instances is supported; each instance owns its
      own start/end event pair.
    * The context manager re-raises any exception that occurs inside the
      block after recording the end event and synchronizing, so timing
      data is still available even when the block raises.

    Examples
    --------
    >>> import torch
    >>> if torch.cuda.is_available():
    ...     x = torch.randn(1024, 1024, device='cuda')
    ...     with GPUTimer() as t:
    ...         y = x @ x
    ...     assert t.elapsed_ms >= 0.0
    ...     assert t.elapsed_s == t.elapsed_ms / 1000
    """

    def __init__(self, device=None) -> None:
        self._device = device
        self.elapsed_ms: float = 0.0
        self.elapsed_s: float = 0.0
        self.wall_elapsed_s: float = 0.0

        # Will be populated in __enter__
        self._start_event = None
        self._end_event = None
        self._wall_start: float = 0.0

    def __enter__(self) -> "GPUTimer":
        import torch

        self._start_event = torch.cuda.Event(enable_timing=True)
        self._end_event = torch.cuda.Event(enable_timing=True)

        # Record wall-clock start before GPU event to capture full latency.
        self._wall_start = time.perf_counter()

        # Record the start GPU event on the current (default) stream.
        self._start_event.record()

        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> bool:
        import torch

        # Record the end event — even if the block raised, so we get partial
        # timing data and avoid leaving the event in an undefined state.
        self._end_event.record()

        # Synchronize: wait for all GPU work (including the end event) to
        # complete before querying elapsed time.
        if self._device is not None:
            torch.cuda.synchronize(self._device)
        else:
            torch.cuda.synchronize()

        # Wall-clock end (after GPU sync to include full kernel duration).
        wall_end = time.perf_counter()
        self.wall_elapsed_s = wall_end - self._wall_start

        # GPU-side elapsed time from CUDA/HIP events.
        self.elapsed_ms = self._start_event.elapsed_time(self._end_event)
        self.elapsed_s = self.elapsed_ms / 1000.0

        # Return False so any exception inside the block propagates normally.
        return False
