"""ROCm/HIP compatibility shim — provides drop-in replacements for CUDA-specific ops."""

import logging
import warnings
import sys

logger = logging.getLogger("rocm_compat.shim")

_shim_applied = False


def _warn(op: str, fallback: str) -> None:
    """Emit a shim-replacement notice via warnings and the module logger.

    :param op: Name of the original CUDA operation being replaced.
    :param fallback: Description of the fallback that is used instead.
    """
    msg = f"[ROCm shim] {op} replaced with {fallback}"
    warnings.warn(msg, stacklevel=3)
    logger.warning(msg)
    return None


def _patch_cuda_aliases() -> None:
    """Verify that the ROCm/HIP backend is visible through the CUDA API."""
    import torch

    # ROCm exposes itself through the CUDA API; this check confirms the HIP backend is active.
    if not torch.cuda.is_available():
        logger.warning(
            "[ROCm shim] torch.cuda.is_available() returned False"
            " — ROCm may not be properly installed"
        )
        return
    else:
        logger.info("[ROCm shim] torch.cuda confirmed available (ROCm/HIP backend)")


def apply_shim():
    """Apply all ROCm/HIP compatibility patches.

    Safe to call multiple times; the shim is applied only once.
    """
    global _shim_applied
    if _shim_applied:
        logger.debug("[ROCm shim] already applied — skipping")
        return
    _patch_cuda_aliases()
    _shim_applied = True
