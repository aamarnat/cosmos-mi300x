"""
rocm_compat/shim.py
-------------------
Compatibility shim that patches PyTorch entry-points so that code written
against the CUDA API continues to work transparently on AMD GPUs via the
ROCm/HIP backend.

Usage
-----
Call ``apply_shim()`` *once*, before any Cosmos or model-code imports::

    from rocm_compat.shim import apply_shim
    apply_shim()

All torch imports are deferred to function bodies so that importing this
module never triggers a full torch initialisation cycle.
"""

import logging
import sys
import warnings

logger = logging.getLogger("rocm_compat.shim")

# Guard against apply_shim() being called more than once.
_shim_applied = False


def _warn(op: str, fallback: str) -> None:
    """Emit a shim-replacement notice through both warnings and the logger."""
    msg = f"[ROCm shim] {op} replaced with {fallback}"
    warnings.warn(msg, stacklevel=3)
    logger.warning(msg)


def _patch_cuda_aliases() -> None:
    """Verify ROCm visibility and patch CUDA ops that lack HIP support.

    ROCm/HIP exposes itself via ``torch.cuda.*`` so unmodified CUDA code runs
    without source changes.  This function confirms the HIP runtime registered
    under the CUDA namespace, then patches ops that misbehave on ROCm.
    """
    # Torch is imported here — not at module level — so that importing
    # rocm_compat.shim never triggers torch's expensive C-extension load.
    import torch  # noqa: PLC0415

    if not torch.cuda.is_available():
        logger.warning(
            "[ROCm shim] torch.cuda.is_available() returned False"
            " — ROCm may not be properly installed"
        )
        return
    logger.info("[ROCm shim] torch.cuda confirmed available (ROCm/HIP backend)")

    # --- Patch: torch.cuda.get_device_capability ---
    # On ROCm the native get_device_capability() reports a synthetic CUDA
    # compute-capability tuple (e.g. (8, 0)) that does not correspond to
    # real hardware.  Downstream code that gates features on this value
    # (e.g. BF16 requiring >= (8, 0)) may make wrong decisions.  We wrap
    # it to log the substitution and return the ROCm-provided value with
    # an explicit warning so silent mis-detection is avoided.
    _orig_get_cap = torch.cuda.get_device_capability

    def _get_device_capability_rocm(device=None):
        cap = _orig_get_cap(device)
        _warn("torch.cuda.get_device_capability", f"ROCm HIP shim (reported {cap})")
        return cap

    torch.cuda.get_device_capability = _get_device_capability_rocm


def apply_shim() -> None:
    """Apply all ROCm/HIP compatibility patches (idempotent)."""
    global _shim_applied
    if _shim_applied:
        logger.debug("[ROCm shim] already applied — skipping")
        return
    _patch_cuda_aliases()
    _shim_applied = True
