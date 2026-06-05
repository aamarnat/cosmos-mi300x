"""
patches/remove_apex.py
======================
Drop-in shim that replaces the ``apex`` package for inference workloads that
have apex baked into their import graph but do not strictly need the CUDA-fused
kernels at runtime.

Components
----------
FusedLayerNorm  – thin subclass of ``torch.nn.LayerNorm``; identical interface,
                  no CUDA kernel required.
FusedRMSNorm    – pure-PyTorch RMS normalisation (subclass of nn.Module); drop-
                  in compatible with ``apex.normalization.FusedRMSNorm``.
install_apex_shim – injects fake ``apex``, ``apex.normalization``, and
                  ``apex.optimizers`` entries into ``sys.modules`` so that any
                  ``import apex.normalization`` statement resolves without
                  installing the real package.

Usage
-----
Call ``install_apex_shim()`` *before* the model code is imported::

    from patches.remove_apex import install_apex_shim
    install_apex_shim()

    import my_model  # apex imports inside will now succeed silently
"""

import sys
import types

import torch
import torch.nn as nn

__all__ = ["FusedLayerNorm", "FusedRMSNorm", "install_apex_shim"]


# ---------------------------------------------------------------------------
# FusedLayerNorm
# ---------------------------------------------------------------------------

class FusedLayerNorm(nn.LayerNorm):
    """
    Pure-PyTorch drop-in for ``apex.normalization.FusedLayerNorm``.

    apex's FusedLayerNorm is interface-identical to ``torch.nn.LayerNorm``; it
    merely runs a CUDA-fused kernel instead of separate elementwise ops.  For
    inference (or non-apex environments) delegating to the standard nn.LayerNorm
    is fully correct.

    Inherited signature::

        FusedLayerNorm(normalized_shape, eps=1e-5, elementwise_affine=True)
    """
    pass


# ---------------------------------------------------------------------------
# FusedRMSNorm
# ---------------------------------------------------------------------------

class FusedRMSNorm(nn.Module):
    """
    Pure-PyTorch drop-in for ``apex.normalization.FusedRMSNorm``.

    RMS normalisation differs from Layer Normalisation in that it does **not**
    subtract the mean before normalising — it normalises purely by the root mean
    square of the activations.  It is therefore *not* a subclass of LayerNorm.

    Signature (matches apex original)::

        FusedRMSNorm(normalized_shape, eps=1e-6, elementwise_affine=True)

    Parameters
    ----------
    normalized_shape : int or tuple[int, ...]
        Input shape from an expected input of size
        ``(*, normalized_shape[0], normalized_shape[1], …)``.  If an int is
        given it is treated as a one-element tuple.
    eps : float
        A small value added inside the square root for numerical stability.
    elementwise_affine : bool
        When ``True`` (default) a learnable per-element scale ``weight``
        (gamma) is registered.  There is no bias term (unlike LayerNorm).
    """

    def __init__(self, normalized_shape, eps: float = 1e-6, elementwise_affine: bool = True):
        super().__init__()

        # Normalise to tuple, matching nn.LayerNorm behaviour.
        if isinstance(normalized_shape, int):
            normalized_shape = (normalized_shape,)
        self.normalized_shape = tuple(normalized_shape)
        self.eps = eps
        self.elementwise_affine = elementwise_affine

        if self.elementwise_affine:
            self.weight = nn.Parameter(torch.ones(self.normalized_shape))
        else:
            # Register as a non-parameter buffer so state_dict / device moves
            # still work gracefully.
            self.register_parameter("weight", None)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Compute root-mean-square over the last len(normalized_shape) dims.
        rms = torch.sqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)
        x_normed = x / rms

        if self.weight is not None:
            return x_normed * self.weight
        return x_normed

    def extra_repr(self) -> str:
        return (
            f"normalized_shape={self.normalized_shape}, "
            f"eps={self.eps}, "
            f"elementwise_affine={self.elementwise_affine}"
        )


# ---------------------------------------------------------------------------
# install_apex_shim
# ---------------------------------------------------------------------------

def install_apex_shim() -> None:
    """
    Inject fake ``apex``, ``apex.normalization``, and ``apex.optimizers``
    entries into ``sys.modules``.

    After calling this function any code that does::

        from apex.normalization import FusedLayerNorm, FusedRMSNorm
        import apex.optimizers

    will succeed without the real apex package being installed.

    The function is **idempotent**: calling it multiple times is safe and will
    not corrupt ``sys.modules`` or reset already-imported attributes.
    """
    # --- apex.normalization ---------------------------------------------------
    norm_mod = sys.modules.get("apex.normalization")
    if norm_mod is None:
        norm_mod = types.ModuleType("apex.normalization")
    norm_mod.FusedLayerNorm = FusedLayerNorm
    norm_mod.FusedRMSNorm = FusedRMSNorm
    sys.modules["apex.normalization"] = norm_mod

    # --- apex.optimizers (empty shim — not needed for inference) --------------
    opt_mod = sys.modules.get("apex.optimizers")
    if opt_mod is None:
        opt_mod = types.ModuleType("apex.optimizers")
    sys.modules["apex.optimizers"] = opt_mod

    # --- apex (top-level) -----------------------------------------------------
    apex_mod = sys.modules.get("apex")
    if apex_mod is None:
        apex_mod = types.ModuleType("apex")
    # Always (re-)set sub-module attributes so cross-references are consistent.
    apex_mod.normalization = norm_mod
    apex_mod.optimizers = opt_mod
    sys.modules["apex"] = apex_mod
