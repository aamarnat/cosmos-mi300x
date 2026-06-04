"""
cosmos_rocm_patches/device_cc_patch.py
=======================================

Patches ``torch.cuda.get_device_capability`` and ``torch.version.cuda`` so that
device-capability detection works correctly on ROCm/HIP.

Blocker #3
----------
``get_device_cc()`` checks ``torch.version.cuda`` (which is ``None`` on ROCm),
returns ``0``, and skips optimal attention paths.

Documented Incompatibilities
----------------------------

**Incompatibility 1 — ``torch.version.cuda is None``**

When Cosmos calls ``get_device_cc()``, it checks ``torch.version.cuda``.  On
ROCm this is ``None``, causing the function to return ``0`` and skip optimized
attention.  Downstream code then hits::

    AssertionError: FlashAttention is not available. Please install flash-attn \
or use a CUDA device with compute capability >= 7.5

or falls back silently to naive attention with no error but degraded
performance.

**Incompatibility 2 — ``torch.cuda.get_device_capability()`` may raise on ROCm**

On some ROCm/PyTorch builds, calling ``torch.cuda.get_device_capability()``
raises::

    RuntimeError: HIP error: invalid device ordinal

or returns ``(0, 0)`` when HIP runtime is not fully initialized at import time.

**Incompatibility 3 — ``torch.cuda.get_device_properties().gcnArchName`` missing
on older builds**

On PyTorch < 2.4 with ROCm, accessing ``gcnArchName`` raises::

    AttributeError: 'torch.cuda.CUDADeviceProperties' object has no attribute \
'gcnArchName'

Tested Versions
---------------
- ROCm 6.2.4, HIP 6.2.41133-rocm-rel-6.2, PyTorch 2.6.0+rocm6.2.4
- ROCm 6.3.1, HIP 6.3.42053-rocm-rel-6.3, PyTorch 2.7.0+rocm6.3.1

Resolution
----------
Call ``patch_device_cc()`` **before** any Cosmos import that calls
``get_device_cc()``.  The function:

1. Detects ROCm via ``torch.version.hip``; exits immediately on CUDA builds so
   there is zero risk of affecting a standard CUDA environment.
2. Detects the gfx arch string via ``gcnArchName`` or ``rocm_agent_enumerator``.
3. Maps the gfx arch to a synthetic CUDA compute-capability tuple using the
   ``GFX_ARCH_TO_CC`` dict.
4. Wraps ``torch.cuda.get_device_capability`` with a shim that returns the
   mapped CC, preferring the original function's result if it returns non-zero.
5. Sets ``torch.version.cuda = "12.1"`` when it is ``None``, satisfying every
   ``if torch.version.cuda is not None`` guard in the Cosmos source tree.
"""

from __future__ import annotations

import logging
import subprocess
from typing import Dict, Optional, Tuple

import torch

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Tested versions (recorded for traceability)
# ---------------------------------------------------------------------------

TESTED_VERSIONS: Dict[str, Dict[str, str]] = {
    "rocm_6.2.4": {
        "rocm": "6.2.4",
        "hip": "6.2.41133-rocm-rel-6.2",
        "pytorch": "2.6.0+rocm6.2.4",
    },
    "rocm_6.3.1": {
        "rocm": "6.3.1",
        "hip": "6.3.42053-rocm-rel-6.3",
        "pytorch": "2.7.0+rocm6.3.1",
    },
}

# ---------------------------------------------------------------------------
# gfx arch → synthetic CUDA compute-capability mapping
# ---------------------------------------------------------------------------

GFX_ARCH_TO_CC: Dict[str, Tuple[int, int]] = {
    "gfx942":  (9, 4),   # MI300X, MI300A
    "gfx90a":  (9, 0),   # MI250X, MI250, MI210
    "gfx908":  (8, 0),   # MI100
    "gfx1100": (11, 0),  # Navi 31 / RX 7900 XTX
    "gfx1030": (10, 3),  # Navi 21 / RX 6900 XT
}

DEFAULT_CC: Tuple[int, int] = (9, 0)  # conservative fallback if arch unknown

# CUDA version string injected when torch.version.cuda is None on ROCm.
# "12.1" is chosen because it is the minimum version required by several Cosmos
# capability guards, and it is broadly compatible with the CUDA-compat layer
# that ROCm ships.
_FAKE_CUDA_VERSION: str = "12.1"


# ---------------------------------------------------------------------------
# _detect_gfx_arch
# ---------------------------------------------------------------------------

def _detect_gfx_arch(device: int = 0) -> str:
    """Detect the AMD gfx architecture string for *device*.

    Strategy (tried in order):

    1. ``torch.cuda.get_device_properties(device).gcnArchName`` — parse the
       base arch (e.g. ``"gfx942:sramecc+:xnack-"`` → ``"gfx942"``).
    2. Subprocess: ``rocm_agent_enumerator -t GPU`` and parse output.
    3. If both fail, return ``"unknown"`` and log a warning.

    Returns
    -------
    str
        The base gfx architecture string (e.g. ``"gfx942"``) or ``"unknown"``.
    """
    # --- Strategy 1: gcnArchName from device properties -------------------
    try:
        props = torch.cuda.get_device_properties(device)
        gcn_arch_name: str = props.gcnArchName  # type: ignore[attr-defined]
        # gcnArchName may look like "gfx942:sramecc+:xnack-"; we want "gfx942"
        base_arch = gcn_arch_name.split(":")[0].strip()
        if base_arch:
            return base_arch
    except AttributeError:
        # Incompatibility 3: gcnArchName missing on PyTorch < 2.4 with ROCm.
        # AttributeError: 'torch.cuda.CUDADeviceProperties' object has no
        # attribute 'gcnArchName'
        logger.debug(
            "[device_cc_patch] gcnArchName not available on this PyTorch build, "
            "falling back to rocm_agent_enumerator."
        )
    except Exception as exc:
        # Incompatibility 2: get_device_properties may itself raise
        # RuntimeError: HIP error: invalid device ordinal
        logger.debug(
            "[device_cc_patch] get_device_properties failed: %s. "
            "Falling back to rocm_agent_enumerator.",
            exc,
        )

    # --- Strategy 2: rocm_agent_enumerator --------------------------------
    try:
        result = subprocess.run(
            ["rocm_agent_enumerator", "-t", "GPU"],
            capture_output=True,
            text=True,
            timeout=10,
        )
        if result.returncode == 0:
            # Output is one arch per line, e.g.:
            #   gfx942
            #   gfx942
            # (one line per CU/device). Take the first non-empty line.
            for line in result.stdout.strip().splitlines():
                arch = line.strip()
                if arch and arch.startswith("gfx"):
                    return arch
    except FileNotFoundError:
        logger.debug(
            "[device_cc_patch] rocm_agent_enumerator not found on PATH."
        )
    except Exception as exc:
        logger.debug(
            "[device_cc_patch] rocm_agent_enumerator failed: %s", exc
        )

    # --- Strategy 3: give up ----------------------------------------------
    logger.warning(
        "[device_cc_patch] Could not detect gfx arch via gcnArchName or "
        "rocm_agent_enumerator. Will use DEFAULT_CC %s.",
        DEFAULT_CC,
    )
    return "unknown"


# ---------------------------------------------------------------------------
# patch_device_cc
# ---------------------------------------------------------------------------

def patch_device_cc() -> None:
    """Patch CUDA / device-capability helpers for ROCm compatibility.

    Safe to call unconditionally: the function is a no-op on non-ROCm builds.

    After this call:

    * ``torch.cuda.get_device_capability(device)`` will return the synthetic
      CC tuple corresponding to the detected gfx arch (e.g. ``(9, 4)`` for
      MI300X/gfx942), preferring the original function's result if it already
      returns a non-zero value.
    * ``torch.version.cuda`` will equal ``"12.1"`` instead of ``None``, so
      that version-check guards in the Cosmos codebase do not short-circuit.
    """
    # ------------------------------------------------------------------
    # Guard: only apply on ROCm builds
    # ------------------------------------------------------------------
    if torch.version.hip is None:
        return  # Running on CUDA — nothing to do

    hip_version: str = torch.version.hip  # e.g. "6.2.41133-rocm-rel-6.2"

    # ------------------------------------------------------------------
    # 1. Detect gfx arch
    # ------------------------------------------------------------------
    arch: str = _detect_gfx_arch()

    # ------------------------------------------------------------------
    # 2. Look up (major, minor) from GFX_ARCH_TO_CC
    # ------------------------------------------------------------------
    if arch == "unknown" or arch not in GFX_ARCH_TO_CC:
        cc: Tuple[int, int] = DEFAULT_CC
        print(
            f"[device_cc_patch] WARNING: Unknown gfx arch '{arch}', "
            f"using fallback CC {DEFAULT_CC}. "
            f"Verify this is correct for your GPU."
        )
    else:
        cc = GFX_ARCH_TO_CC[arch]

    # ------------------------------------------------------------------
    # 3. Wrap get_device_capability
    # ------------------------------------------------------------------
    _original_get_device_capability = torch.cuda.get_device_capability

    def _patched_get_device_capability(device: Optional[int] = None) -> Tuple[int, int]:
        """Return the mapped CC, preferring the original if it works."""
        try:
            result = _original_get_device_capability(device)
            # Some ROCm builds return (0, 0) instead of raising; treat that
            # as a failed lookup and substitute the mapped value.
            if result is not None and result != (0, 0):
                return result
        except Exception:
            # Incompatibility 2: RuntimeError: HIP error: invalid device ordinal
            pass
        return cc

    torch.cuda.get_device_capability = _patched_get_device_capability  # type: ignore[assignment]

    # ------------------------------------------------------------------
    # 4. Set torch.version.cuda if it is None
    # ------------------------------------------------------------------
    if torch.version.cuda is None:
        torch.version.cuda = _FAKE_CUDA_VERSION  # type: ignore[attr-defined]

    # ------------------------------------------------------------------
    # 5. Diagnostic
    # ------------------------------------------------------------------
    print(
        f"[device_cc_patch] ROCm detected (HIP {hip_version}), "
        f"gfx arch: {arch}, "
        f"patched device_capability → {cc}, "
        f"torch.version.cuda → '{_FAKE_CUDA_VERSION}'"
    )
