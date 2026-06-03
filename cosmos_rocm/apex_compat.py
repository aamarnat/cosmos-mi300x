"""
cosmos_rocm/apex_compat.py
==========================

ROCm-compatible drop-in replacements for ``apex.normalization.FusedRMSNorm``
and ``apex.normalization.MixedFusedRMSNorm``.

This module provides two public ``nn.Module`` classes that mirror the
signatures of their apex counterparts:

* :class:`FusedRMSNorm`       — replaces ``apex.normalization.FusedRMSNorm``
* :class:`MixedFusedRMSNorm`  — replaces ``apex.normalization.MixedFusedRMSNorm``

Two convenience namespace objects (:data:`_ApexNormalization` and
:data:`apex`) expose the classes through attribute-style access so that
import shims can do::

    import cosmos_rocm.apex_compat as apex
    norm = apex.normalization.FusedRMSNorm(hidden_size)

Kernel replacement (team rule — document every replacement)
-----------------------------------------------------------
BEFORE::

    from apex.normalization import FusedRMSNorm   # CUDA-only fused kernel

AFTER::

    from cosmos_rocm.apex_compat import FusedRMSNorm
    # Uses torch.nn.functional.rms_norm (PyTorch >= 2.4) which maps to
    # optimised ROCm/HIP kernels (MIOpen / composable-kernel).
    # Falls back to a manual float32 implementation on older PyTorch.

Error-propagation policy
-------------------------
No ``try / except`` block wraps any tensor operation or kernel call.
HIP / CUDA errors propagate naturally to the caller exactly as the
underlying runtime emits them.

Numerical correctness
----------------------
The manual fallback upcasts to ``float32`` for the variance computation
to avoid fp16 / bf16 precision loss, then casts the result back to the
original dtype.
"""

from __future__ import annotations

import logging
import warnings
from typing import Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F

# ---------------------------------------------------------------------------
# Logger
# ---------------------------------------------------------------------------
logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Detect whether torch.nn.functional.rms_norm is available (PyTorch >= 2.4).
# ---------------------------------------------------------------------------
_HAS_NATIVE_RMS_NORM: bool = hasattr(F, "rms_norm")

if _HAS_NATIVE_RMS_NORM:
    logger.info(
        "torch.nn.functional.rms_norm detected (PyTorch >= 2.4). "
        "FusedRMSNorm will use the native optimised kernel path."
    )
else:
    logger.info(
        "torch.nn.functional.rms_norm NOT detected (PyTorch < 2.4). "
        "FusedRMSNorm will use the manual float32 fallback path."
    )


# ---------------------------------------------------------------------------
# Manual fallback implementation
# ---------------------------------------------------------------------------


def _manual_rms_norm(
    x: torch.Tensor,
    normalized_shape: Tuple[int, ...],
    weight: Union[torch.Tensor, None],
    eps: float,
) -> torch.Tensor:
    """Compute RMS normalisation without ``torch.nn.functional.rms_norm``.

    This is the manual fallback used when ``torch.nn.functional.rms_norm``
    is unavailable (PyTorch < 2.4).

    Numerical correctness (team rule)
    ----------------------------------
    The input is upcast to ``float32`` for the variance computation to
    avoid fp16 / bf16 precision loss.  The result is cast back to the
    original input dtype before returning.

    HIP error surfacing (team rule)
    --------------------------------
    This function does **not** wrap any tensor operation in a bare
    ``try / except``.  Any HIP / CUDA runtime errors propagate naturally
    to the caller.

    Parameters
    ----------
    x : torch.Tensor
        Input tensor.
    normalized_shape : tuple[int, ...]
        Shape of the dimensions to normalise over (unused in the
        computation itself, kept for API symmetry with ``F.rms_norm``).
    weight : torch.Tensor or None
        Optional learnable scale parameter.
    eps : float
        Small constant for numerical stability.

    Returns
    -------
    torch.Tensor
        RMS-normalised tensor with the same shape and dtype as *x*.
    """
    input_dtype = x.dtype
    x = x.to(torch.float32)
    variance = x.pow(2).mean(-1, keepdim=True)
    x = x * torch.rsqrt(variance + eps)
    if weight is not None:
        x = x * weight.float()
    return x.to(input_dtype)


# ---------------------------------------------------------------------------
# FusedRMSNorm
# ---------------------------------------------------------------------------


class FusedRMSNorm(nn.Module):
    """RMS LayerNorm — drop-in replacement for ``apex.normalization.FusedRMSNorm``.

    On PyTorch >= 2.4 the forward pass delegates to
    ``torch.nn.functional.rms_norm``, which on ROCm dispatches to an
    optimised MIOpen / composable-kernel RMS-norm kernel.  On older
    runtimes a numerically equivalent manual computation is used instead.

    Kernel replacement (team rule — document every replacement)
    -----------------------------------------------------------
    BEFORE (apex — CUDA-only fused kernel)::

        from apex.normalization import FusedRMSNorm
        norm = FusedRMSNorm(hidden_size, eps=1e-6)
        y = norm(x)

    AFTER (this shim — torch native / manual fallback)::

        from cosmos_rocm.apex_compat import FusedRMSNorm
        norm = FusedRMSNorm(hidden_size, eps=1e-6)
        y = norm(x)   # uses F.rms_norm when available (PyTorch >= 2.4)

    Attributes
    ----------
    normalized_shape : tuple[int, ...]
        Shape of the dimensions over which RMS is computed.
    eps : float
        Small constant for numerical stability.
    elementwise_affine : bool
        Whether a learnable per-element scale is applied.
    weight : nn.Parameter or None
        Learnable scale of shape ``normalized_shape``, initialised to ones.
        ``None`` when *elementwise_affine* is ``False``.

    Parameters
    ----------
    normalized_shape : int or tuple[int, ...]
        Shape of the dimensions over which RMS is computed (the trailing
        dimensions of the input tensor).  An ``int`` is treated as a
        1-element tuple ``(normalized_shape,)``, matching the behaviour of
        ``torch.nn.LayerNorm``.
    eps : float
        Small constant added to the variance for numerical stability.
        Defaults to ``1e-6``, matching apex's default.
    elementwise_affine : bool
        If ``True`` (default), a learnable per-element scale parameter
        ``weight`` of shape *normalized_shape* is registered.  When
        ``False`` no learnable parameters are created and the output is
        simply the RMS-normalised input.
    """

    def __init__(
        self,
        normalized_shape: Union[int, Tuple[int, ...]],
        eps: float = 1e-6,
        elementwise_affine: bool = True,
    ) -> None:
        super().__init__()

        # Normalise to tuple, matching torch.nn.LayerNorm convention.
        if isinstance(normalized_shape, int):
            normalized_shape = (normalized_shape,)
        self.normalized_shape: Tuple[int, ...] = tuple(normalized_shape)
        self.eps: float = eps
        self.elementwise_affine: bool = elementwise_affine

        if self.elementwise_affine:
            self.weight = nn.Parameter(torch.ones(self.normalized_shape))
        else:
            self.register_parameter("weight", None)

    # ------------------------------------------------------------------
    # forward
    # ------------------------------------------------------------------

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply RMS normalisation to *x*.

        Two code paths are available:

        * **PyTorch >= 2.4** — ``torch.nn.functional.rms_norm`` is used
          directly.  On ROCm this maps to the optimised composable-kernel
          RMS-norm kernel (hipified from the CUDA fused kernel).
        * **PyTorch < 2.4** — ``_manual_rms_norm`` fallback: cast to
          ``float32``, compute the variance, multiply by the reciprocal
          square root, optionally scale by ``self.weight``, then cast back
          to the original dtype.

        HIP / CUDA errors propagate without interception.

        Parameters
        ----------
        x : torch.Tensor
            Input tensor whose trailing dimensions match
            ``self.normalized_shape``.

        Returns
        -------
        torch.Tensor
            RMS-normalised tensor of the same shape and dtype as *x*.
        """
        if _HAS_NATIVE_RMS_NORM:
            # PREFER HIPIFIED OPERATOR (team rule): this maps to the
            # optimised ROCm composable-kernel on AMD GPUs.
            return F.rms_norm(x, self.normalized_shape, self.weight, self.eps)

        # FALLBACK: manual computation for PyTorch < 2.4.
        return _manual_rms_norm(x, self.normalized_shape, self.weight, self.eps)

    # ------------------------------------------------------------------
    # extra_repr
    # ------------------------------------------------------------------

    def extra_repr(self) -> str:
        """Return a concise string describing the layer's configuration."""
        return (
            f"{self.normalized_shape}, "
            f"eps={self.eps}, "
            f"elementwise_affine={self.elementwise_affine}"
        )

    # ------------------------------------------------------------------
    # reset_parameters
    # ------------------------------------------------------------------

    def reset_parameters(self) -> None:
        """Re-initialise learnable parameters to their default values."""
        if self.weight is not None:
            torch.nn.init.ones_(self.weight)


# ---------------------------------------------------------------------------
# MixedFusedRMSNorm
# ---------------------------------------------------------------------------


class MixedFusedRMSNorm(FusedRMSNorm):
    """Mixed-precision RMS LayerNorm — drop-in replacement for
    ``apex.normalization.MixedFusedRMSNorm``.

    apex's ``MixedFusedRMSNorm`` stores the weight in ``float32`` while
    accepting lower-precision inputs.  Our :class:`FusedRMSNorm` already
    handles mixed precision correctly — ``F.rms_norm`` uses PyTorch's
    type-promotion rules, and the manual fallback explicitly upcasts to
    ``float32`` — so this subclass inherits everything without
    modification.

    Kernel replacement
    ------------------
    BEFORE::

        from apex.normalization import MixedFusedRMSNorm
        norm = MixedFusedRMSNorm(hidden_size)

    AFTER::

        from cosmos_rocm.apex_compat import MixedFusedRMSNorm
        norm = MixedFusedRMSNorm(hidden_size)   # identical interface
    """

    pass


# ---------------------------------------------------------------------------
# Namespace helpers — enable ``apex.normalization.FusedRMSNorm`` access
# ---------------------------------------------------------------------------


class _ApexNormalization:
    """Namespace object that mimics the ``apex.normalization`` module.

    Allows import shims to expose the replacement classes through the same
    dotted-attribute path that application code already uses::

        import cosmos_rocm.apex_compat as apex
        norm = apex.normalization.FusedRMSNorm(hidden_size)
    """

    FusedRMSNorm = FusedRMSNorm
    MixedFusedRMSNorm = MixedFusedRMSNorm


class _ApexModule:
    """Top-level namespace object that mimics the ``apex`` package.

    Provides attribute-style access to the ``normalization`` sub-namespace::

        import cosmos_rocm.apex_compat as apex
        norm = apex.normalization.FusedRMSNorm(hidden_size)
    """

    normalization = _ApexNormalization()


# ---------------------------------------------------------------------------
# Module-level singleton
# ---------------------------------------------------------------------------

#: Singleton providing ``apex.normalization.*`` attribute-style access.
apex = _ApexModule()

# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

__all__ = ["FusedRMSNorm", "MixedFusedRMSNorm", "apex"]

logger.debug(
    "cosmos_rocm.apex_compat loaded successfully. "
    "Exports: %s. Native rms_norm: %s.",
    __all__,
    _HAS_NATIVE_RMS_NORM,
)
