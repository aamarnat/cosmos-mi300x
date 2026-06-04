"""
cosmos_rocm_patches/device_cc_patch.py
=======================================
Patches ``torch.cuda.get_device_capability`` and ``torch.version.cuda`` so
that device-capability detection works correctly on ROCm/HIP.

Incompatibility
---------------
``torch.version.cuda`` is ``None`` on ROCm builds of PyTorch. Several helpers
in the Cosmos codebase (e.g. ``get_device_cc()``) gate their logic on::

    if torch.version.cuda is not None:
        ...

When that guard short-circuits the function returns 0 (or an equivalent
sentinel), which causes every optimised attention code-path (FlashAttention,
memory-efficient attention, etc.) to be silently disabled in favour of a slow
fallback — or in some configurations triggers an assertion failure.

Additionally, ``torch.cuda.get_device_capability()`` may raise on certain ROCm
builds when the HIP runtime is unable to map the gfx arch string to a CUDA SM
version, producing an ``AttributeError`` or ``RuntimeError`` at import time
rather than returning a meaningful ``(major, minor)`` tuple.

Resolution
----------
Call ``patch_device_cc()`` **before** any Cosmos import that calls
``get_device_cc()``.  The function:

1. Detects ROCm via ``torch.version.hip``; exits immediately on CUDA builds so
   there is zero risk of affecting a standard CUDA environment.
2. Wraps ``torch.cuda.get_device_capability`` with a thin shim that catches any
   exception and falls back to ``(9, 4)`` — the capability tuple for the AMD
   MI300X / gfx942 accelerator.
3. Sets ``torch.version.cuda = "12.1"`` when it is ``None``, satisfying every
   ``if torch.version.cuda is not None`` guard in the Cosmos source tree.

Tested with: ROCm 6.x / HIP 6.x, PyTorch 2.6.x+rocm6.x – 2.10.x+rocm7.x
"""

import torch

# ---------------------------------------------------------------------------
# MI300X / gfx942 fallback capability tuple
# ---------------------------------------------------------------------------

_ROCM_FALLBACK_CAPABILITY: tuple[int, int] = (9, 4)

# CUDA version string injected when torch.version.cuda is None on ROCm.
# "12.1" is chosen because it is the minimum version required by several
# Cosmos capability guards, and it is broadly compatible with the CUDA-compat
# layer that ROCm ships.
_FAKE_CUDA_VERSION: str = "12.1"


# ---------------------------------------------------------------------------
# patch_device_cc
# ---------------------------------------------------------------------------

def patch_device_cc() -> None:
    """Patch CUDA/device-capability helpers for ROCm compatibility.

    Safe to call unconditionally: the function is a no-op on non-ROCm builds.

    After this call:

    * ``torch.cuda.get_device_capability(device)`` will return ``(9, 4)``
      instead of raising an exception on MI300X / gfx942.
    * ``torch.version.cuda`` will equal ``"12.1"`` instead of ``None``, so
      that version-check guards in the Cosmos codebase do not short-circuit.
    """
    # ------------------------------------------------------------------
    # Guard: only apply on ROCm builds
    # ------------------------------------------------------------------
    if torch.version.hip is None:
        return  # Running on CUDA — nothing to do

    hip_version: str = torch.version.hip  # e.g. "6.3.42134-d9c2b1b9"

    # ------------------------------------------------------------------
    # 1. Wrap get_device_capability to fall back to (9, 4) on failure
    # ------------------------------------------------------------------
    _original_get_device_capability = torch.cuda.get_device_capability

    def _patched_get_device_capability(device=None):
        try:
            result = _original_get_device_capability(device)
            # Some ROCm builds return (0, 0) instead of raising; treat that
            # as a failed lookup and substitute the known-good fallback.
            if result == (0, 0):
                return _ROCM_FALLBACK_CAPABILITY
            return result
        except Exception:
            return _ROCM_FALLBACK_CAPABILITY

    torch.cuda.get_device_capability = _patched_get_device_capability

    # ------------------------------------------------------------------
    # 2. Set torch.version.cuda if it is None
    # ------------------------------------------------------------------
    if torch.version.cuda is None:
        torch.version.cuda = _FAKE_CUDA_VERSION

    # ------------------------------------------------------------------
    # Diagnostic
    # ------------------------------------------------------------------
    print(
        f"[device_cc_patch] ROCm detected (HIP {hip_version}), "
        f"patched device_capability → {_ROCM_FALLBACK_CAPABILITY}, "
        f"torch.version.cuda → '{_FAKE_CUDA_VERSION}'"
    )
