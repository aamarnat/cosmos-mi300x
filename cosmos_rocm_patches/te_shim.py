"""
cosmos_rocm_patches/te_shim.py
==============================
Pure-PyTorch replacement for ``transformer_engine`` (TE).

Incompatibility
---------------
``ImportError: No module named 'transformer_engine'``
transformer_engine has no ROCm/HIP support.
Tested with ROCm 6.x / HIP.

Fix
---
Call ``install_te_shim()`` **before** any cosmos import that touches TE.
This injects a fake ``transformer_engine`` / ``transformer_engine.pytorch``
module tree into ``sys.modules`` so that every ``import transformer_engine``
in the model code resolves to the pure-PyTorch classes below.

All TE classes used by Cosmos 2.5 are covered:

- ``RMSNorm``            – replaces TE fused RMS norm
- ``LayerNorm``          – thin wrapper around nn.LayerNorm
- ``Linear``             – thin wrapper around nn.Linear (drops TE kwargs)
- ``DotProductAttention``– wraps F.scaled_dot_product_attention
                           (routes to CK/Composable-Kernel on ROCm)
- ``fp8_autocast``       – no-op context manager (FP8 unsupported on ROCm)
"""

from __future__ import annotations

import sys
import types
from contextlib import contextmanager

import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# RMSNorm
# ---------------------------------------------------------------------------

class RMSNorm(nn.Module):
    """Root-Mean-Square Layer Normalization (pure PyTorch).

    Matches the TE ``RMSNorm`` signature used in Cosmos 2.5:
    ``RMSNorm(hidden_size, eps=1e-6)``
    """

    def __init__(self, hidden_size: int, eps: float = 1e-6, **kwargs) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(hidden_size))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Cast to float32 for numerical stability, then cast back
        orig_dtype = x.dtype
        x = x.float()
        rms = torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        x = x * rms
        return (self.weight * x).to(orig_dtype)


# ---------------------------------------------------------------------------
# LayerNorm
# ---------------------------------------------------------------------------

class LayerNorm(nn.LayerNorm):
    """Thin wrapper around ``nn.LayerNorm`` that absorbs TE-specific kwargs."""

    def __init__(self, hidden_size: int, eps: float = 1e-5, **kwargs) -> None:
        # nn.LayerNorm takes normalized_shape as first arg
        super().__init__(normalized_shape=hidden_size, eps=eps)


# ---------------------------------------------------------------------------
# Linear
# ---------------------------------------------------------------------------

class Linear(nn.Linear):
    """Thin wrapper around ``nn.Linear`` that drops TE-specific kwargs.

    TE's Linear accepts kwargs such as ``init_method``, ``bias``,
    ``return_bias``, ``sequence_parallel``, etc.  We keep ``bias`` and
    discard the rest.
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        bias: bool = True,
        **kwargs,  # absorb TE-specific kwargs (init_method, etc.)
    ) -> None:
        super().__init__(in_features, out_features, bias=bias)


# ---------------------------------------------------------------------------
# DotProductAttention
# ---------------------------------------------------------------------------

class DotProductAttention(nn.Module):
    """Multi-head dot-product attention via ``F.scaled_dot_product_attention``.

    On ROCm, PyTorch dispatches SDPA to Composable Kernel (CK) flash-attention
    kernels automatically, so no additional dependencies are required.

    Matches the TE ``DotProductAttention`` constructor signature used by
    Cosmos 2.5::

        DotProductAttention(
            num_attention_heads,
            kv_channels,
            attention_dropout=0.0,
            **kwargs,
        )
    """

    def __init__(
        self,
        num_attention_heads: int,
        kv_channels: int,
        attention_dropout: float = 0.0,
        **kwargs,
    ) -> None:
        super().__init__()
        self.num_heads = num_attention_heads
        self.head_dim = kv_channels
        self.dropout_p = attention_dropout

    def forward(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        **kwargs,
    ) -> torch.Tensor:
        """
        Args:
            query: ``(B, S, num_heads * head_dim)`` or
                   ``(B, num_heads, S, head_dim)``
            key:   same layout as query
            value: same layout as query
            attention_mask: optional boolean / additive mask

        Returns:
            Attention output with the same layout as the input.
        """
        # Cosmos 2.5 passes tensors shaped (B, S, H*D); reshape for SDPA.
        def _to_multihead(t: torch.Tensor) -> torch.Tensor:
            if t.dim() == 3:
                B, S, _ = t.shape
                return t.view(B, S, self.num_heads, self.head_dim).transpose(1, 2)
            return t  # already (B, H, S, D)

        q = _to_multihead(query)
        k = _to_multihead(key)
        v = _to_multihead(value)

        dropout_p = self.dropout_p if self.training else 0.0

        out = F.scaled_dot_product_attention(
            q, k, v,
            attn_mask=attention_mask,
            dropout_p=dropout_p,
        )

        # Reshape back: (B, H, S, D) → (B, S, H*D)
        if query.dim() == 3:
            B, _H, S, _D = out.shape
            out = out.transpose(1, 2).contiguous().view(B, S, self.num_heads * self.head_dim)

        return out


# ---------------------------------------------------------------------------
# fp8_autocast
# ---------------------------------------------------------------------------

@contextmanager
def fp8_autocast(enabled: bool = False, **kwargs):
    """No-op FP8 autocast context manager.

    FP8 is not supported on ROCm; this silently skips the FP8 path so that
    code guarded by ``with fp8_autocast(enabled=True):`` continues to run in
    the default (BF16/FP16) precision.
    """
    yield


# ---------------------------------------------------------------------------
# install_te_shim
# ---------------------------------------------------------------------------

def install_te_shim() -> None:
    """Inject a fake ``transformer_engine`` module tree into ``sys.modules``.

    After this call, any subsequent::

        import transformer_engine as te
        from transformer_engine.pytorch import RMSNorm

    will resolve to the pure-PyTorch shims defined in this file.
    Safe to call multiple times (idempotent).
    """

    # --- transformer_engine (top-level) ------------------------------------
    te_mod = types.ModuleType("transformer_engine")
    te_mod.__package__ = "transformer_engine"
    te_mod.__path__ = []  # mark as package

    # --- transformer_engine.pytorch ----------------------------------------
    te_pt_mod = types.ModuleType("transformer_engine.pytorch")
    te_pt_mod.__package__ = "transformer_engine.pytorch"
    te_pt_mod.__path__ = []

    # Populate with shim classes
    te_pt_mod.RMSNorm = RMSNorm
    te_pt_mod.LayerNorm = LayerNorm
    te_pt_mod.Linear = Linear
    te_pt_mod.DotProductAttention = DotProductAttention
    te_pt_mod.fp8_autocast = fp8_autocast

    # --- transformer_engine.pytorch.attention ------------------------------
    te_pt_attn_mod = types.ModuleType("transformer_engine.pytorch.attention")
    te_pt_attn_mod.__package__ = "transformer_engine.pytorch.attention"
    te_pt_attn_mod.__path__ = []
    te_pt_attn_mod.DotProductAttention = DotProductAttention

    # Wire sub-modules onto parents
    te_mod.pytorch = te_pt_mod
    te_pt_mod.attention = te_pt_attn_mod

    # Inject into sys.modules
    sys.modules.setdefault("transformer_engine", te_mod)
    sys.modules.setdefault("transformer_engine.pytorch", te_pt_mod)
    sys.modules.setdefault("transformer_engine.pytorch.attention", te_pt_attn_mod)

    print("[te_shim] transformer_engine replaced with pure-PyTorch fallback")
