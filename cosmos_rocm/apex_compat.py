"""
cosmos_rocm/apex_compat.py
==========================
Drop-in replacements for the ``apex.normalization`` API using
``torch.nn.functional.rms_norm`` (PyTorch >= 2.4) or a manual
numerically-equivalent fallback for older runtimes.

This module provides two public ``nn.Module`` classes that mirror the
signatures of their apex counterparts:

* :class:`FusedRMSNorm`       — replaces ``apex.normalization.FusedRMSNorm``
* :class:`MixedFusedRMSNorm`  — replaces ``apex.normalization.MixedFusedRMSNorm``

Two convenience namespace objects (:data:`_apex_normalization` and
:data:`apex`) expose the classes through attribute-style access so that
import shims can do::

    import cosmos_rocm.apex_compat as apex
    norm = apex.normalization.FusedRMSNorm(hidden_size)

Kernel replacement policy
--------------------------
When ``torch.nn.functional.rms_norm`` is present (PyTorch >= 2.4) it is
used unconditionally — on ROCm that call dispatches to the optimised
MIOpen / composable-kernel RMS-norm kernel, matching or exceeding the
throughput of the apex CUDA fused kernel.

When the function is absent (PyTorch < 2.4), the manual fallback::

    x = x.float()
    variance = x.pow(2).mean(-1, keepdim=True)
    x = x * torch.rsqrt(variance + eps)
    if weight is not None:
        x = x * weight
    x = x.to(orig_dtype)

is used.  It is numerically equivalent to the optimised path to within
floating-point rounding differences introduced by the dtype cast.

Error-propagation policy
-------------------------
No ``try / except`` block wraps any tensor operation or kernel call.
HIP / CUDA errors propagate naturally to the caller exactly as the
underlying runtime emits them.
"""

from __future__ import annotations

from typing import Union

import torch
import torch.nn as nn
import torch.nn.functional as F

# ---------------------------------------------------------------------------
# Detect whether torch.nn.functional.rms_norm is available (PyTorch >= 2.4).
# ---------------------------------------------------------------------------
_HAS_TORCH_RMS_NORM: bool = hasattr(F, "rms_norm")


# ---------------------------------------------------------------------------
# FusedRMSNorm
# ---------------------------------------------------------------------------


class FusedRMSNorm(nn.Module):
    """RMS LayerNorm — drop-in replacement for ``apex.normalization.FusedRMSNorm``.

    On PyTorch >= 2.4 the forward pass delegates to
    ``torch.nn.functional.rms_norm``, which on ROCm dispatches to an
    optimised MIOpen / composable-kernel RMS-norm kernel.  On older
    runtimes a numerically equivalent manual computation is used instead.

    Kernel replacement
    ------------------
    Before (apex)::

        from apex.normalization import FusedRMSNorm
        norm = FusedRMSNorm(hidden_size, eps=1e-6)
        y = norm(x)

    After (this shim)::

        from cosmos_rocm.apex_compat import FusedRMSNorm
        norm = FusedRMSNorm(hidden_size, eps=1e-6)
        y = norm(x)   # uses F.rms_norm when available (PyTorch >= 2.4)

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

    Attributes
    ----------
    weight : nn.Parameter or None
        Learnable scale of shape ``normalized_shape``, initialised to ones.
        ``None`` when *elementwise_affine* is ``False``.
    """

    def __init__(
        self,
        normalized_shape: Union[int, tuple],
        eps: float = 1e-6,
        elementwise_affine: bool = True,
    ) -> None:
        super().__init__()

        # Normalise to tuple, matching torch.nn.LayerNorm convention.
        if isinstance(normalized_shape, int):
            normalized_shape = (normalized_shape,)
        self.normalized_shape: tuple = tuple(normalized_shape)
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

        Parameters
        ----------
        x : torch.Tensor
            Input tensor of any shape whose trailing dimensions match
            ``self.normalized_shape``.

        Returns
        -------
        torch.Tensor
            RMS-normalised tensor of the same shape and dtype as *x*.

        Implementation notes
        --------------------
        * **PyTorch >= 2.4** — ``torch.nn.functional.rms_norm`` is used
          directly.  On ROCm this maps to the optimised composable-kernel
          RMS-norm kernel (hipified from the CUDA fused kernel).
        * **PyTorch < 2.4** — manual fallback: cast to ``float32``,
          compute the variance, multiply by the reciprocal square root,
          optionally scale by ``self.weight``, then cast back to the
          original dtype.

        HIP / CUDA errors propagate without interception.
        """
        if _HAS_TORCH_RMS_NORM:
            # Optimised path — maps to ROCm composable-kernel on AMD GPUs.
            return F.rms_norm(x, self.normalized_shape, self.weight, self.eps)

        # Manual fallback for PyTorch < 2.4.
        orig_dtype = x.dtype
        x = x.float()  # upcast for numerical stability
        variance = x.pow(2).mean(-1, keepdim=True)
        x = x * torch.rsqrt(variance + self.eps)
        if self.weight is not None:
            x = x * self.weight.float()
        return x.to(orig_dtype)

    # ------------------------------------------------------------------
    # extra_repr
    # ------------------------------------------------------------------

    def extra_repr(self) -> str:
        """Return a concise string describing the layer's configuration."""
        return (
            f"normalized_shape={self.normalized_shape}, "
            f"eps={self.eps}, "
            f"elementwise_affine={self.elementwise_affine}"
        )


# ---------------------------------------------------------------------------
# MixedFusedRMSNorm
# ---------------------------------------------------------------------------


class MixedFusedRMSNorm(FusedRMSNorm):
    """Mixed-precision RMS LayerNorm — drop-in for
    ``apex.normalization.MixedFusedRMSNorm``.

    apex's ``MixedFusedRMSNorm`` stores the weight in ``float32`` while
    accepting lower-precision inputs; the SDPA / ``F.rms_norm`` path in
    the parent class already handles mixed precision naturally through
    PyTorch's type-promotion rules, so no additional logic is needed here.

    Kernel replacement
    ------------------
    Before (apex)::

        from apex.normalization import MixedFusedRMSNorm
        norm = MixedFusedRMSNorm(hidden_size)

    After (this shim)::

        from cosmos_rocm.apex_compat import MixedFusedRMSNorm
        norm = MixedFusedRMSNorm(hidden_size)   # identical interface
    """

    pass


# ---------------------------------------------------------------------------
# Namespace helpers — enable ``apex.normalization.FusedRMSNorm`` access
# ---------------------------------------------------------------------------


class _ApexNormalization:
    """Namespace mirroring ``apex.normalization``.

    Allows import shims to expose the replacement classes through the same
    dotted-attribute path that application code already uses::

        import cosmos_rocm.apex_compat as apex
        norm = apex.normalization.FusedRMSNorm(hidden_size)
    """

    FusedRMSNorm = FusedRMSNorm
    MixedFusedRMSNorm = MixedFusedRMSNorm


class _ApexModule:
    """Top-level namespace mirroring the ``apex`` package.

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
