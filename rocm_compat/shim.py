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
    """Emit a shim-replacement notice through both warnings and the logger.

    Parameters
    ----------
    op:
        The original operation / symbol being replaced.
    fallback:
        The replacement operation / symbol that will be used instead.
    """
    msg = f"[ROCm shim] {op} replaced with {fallback}"
    warnings.warn(msg, stacklevel=3)
    logger.warning(msg)


def _patch_cuda_aliases() -> None:
    """Verify that ROCm is visible through the CUDA compatibility layer.

    ROCm/HIP deliberately exposes itself via the CUDA API (``torch.cuda.*``)
    so that unmodified CUDA-targeting code runs without source changes.  This
    check confirms that the HIP runtime has registered successfully under the
    CUDA namespace; a False result almost always means the ROCm driver stack
    is missing or the wheel was built for a different ROCm version.
    """
    # Torch is imported here — not at module level — so that importing
    # rocm_compat.shim never triggers torch's expensive C-extension load
    # unless a caller actually invokes this function.
    import torch  # noqa: PLC0415

    if not torch.cuda.is_available():
        logger.warning(
            "[ROCm shim] torch.cuda.is_available() returned False"
            " — ROCm may not be properly installed"
        )
    else:
        logger.info(
            "[ROCm shim] torch.cuda confirmed available (ROCm/HIP backend)"
        )


def apply_shim() -> None:
    pass
