"""
cosmos_rocm/te_shim.py
----------------------
Drop-in replacement for ``transformer_engine.pytorch``.

Registers itself into ``sys.modules`` so that any code doing

    import transformer_engine.pytorch as te

silently picks up this module instead.  Only standard PyTorch primitives are
used — no CUDA-only or ROCm-only extensions are required.
"""

from __future__ import annotations

import sys
from contextlib import contextmanager
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

# ---------------------------------------------------------------------------
# 1.  RMSNorm
# ---------------------------------------------------------------------------

try:
    # PyTorch >= 2.4 ships a native RMSNorm
    RMSNorm = torch.nn.RMSNorm  # type: ignore[attr-defined]
except AttributeError:
    class RMSNorm(nn.Module):
        """Minimal RMSNorm for PyTorch versions that do not include it natively.

        Extra keyword arguments (e.g. ``sequence_parallel``) are accepted and
        silently ignored so that TE-specific call sites do not crash.
        """

        def __init__(self, hidden_size: int, eps: float = 1e-6, **kwargs) -> None:
            super().__init__()
            self.eps = eps
            self.weight = nn.Parameter(torch.ones(hidden_size))

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            # Compute RMS norm: x / rms(x) * weight
            rms_inv = torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)
            return x * rms_inv * self.weight


# ---------------------------------------------------------------------------
# 2.  DotProductAttention
# ---------------------------------------------------------------------------

class DotProductAttention(nn.Module):
    """Wraps :func:`torch.nn.functional.scaled_dot_product_attention`.

    Handles the TE tensor layout convention ``(seq, batch, heads, dim)`` and
    silently ignores TE-specific kwargs such as ``core_attention_bias_type``
    or ``attn_mask_type``.
    """

    def __init__(
        self,
        num_attention_heads: int,
        kv_channels: int,
        attention_dropout: float = 0.0,
        **kwargs,  # absorb TE-specific kwargs like attn_mask_type, etc.
    ) -> None:
        super().__init__()
        self.num_attention_heads = num_attention_heads
        self.kv_channels = kv_channels
        self.dropout = attention_dropout

    def forward(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        attn_mask: Optional[torch.Tensor] = None,
        **kwargs,  # absorb TE-specific kwargs like core_attention_bias_type
    ) -> torch.Tensor:
        """Compute scaled dot-product attention.

        Accepts tensors in either layout:
        - TE convention ``(seq, batch, heads, dim)``
        - Standard layout ``(batch, heads, seq, dim)``

        A 4-D input whose first dimension is *not* the batch dimension is
        assumed to follow the TE ``(seq, batch, heads, dim)`` convention and
        is transposed accordingly before the SDPA call.
        """
        # TE stores tensors as (seq, batch, heads, dim); SDPA expects
        # (batch, heads, seq, dim).  Detect the TE layout by checking ndim.
        if query.ndim == 4:
            # (seq, batch, heads, dim) -> (batch, heads, seq, dim)
            query = query.permute(1, 2, 0, 3)
            key   = key.permute(1, 2, 0, 3)
            value = value.permute(1, 2, 0, 3)
            te_layout = True
        else:
            te_layout = False

        dropout_p = self.dropout if self.training else 0.0

        out = F.scaled_dot_product_attention(
            query,
            key,
            value,
            attn_mask=attn_mask,
            dropout_p=dropout_p,
        )

        if te_layout:
            # (batch, heads, seq, dim) -> (seq, batch, heads, dim)
            out = out.permute(2, 0, 1, 3)

        return out


# ---------------------------------------------------------------------------
# 3.  FP8 no-ops
# ---------------------------------------------------------------------------

@contextmanager
def fp8_autocast(*args, **kwargs):
    """No-op context manager standing in for TE's FP8 autocast."""
    yield None


@contextmanager
def fp8_model_init(*args, **kwargs):
    """No-op context manager standing in for TE's FP8 model initialisation."""
    yield None


# Placeholder — keeps ``from transformer_engine.pytorch import Float8Tensor``
# from raising an ImportError while signalling clearly that FP8 is disabled.
Float8Tensor = None


# ---------------------------------------------------------------------------
# 4.  Simple re-exports / aliases
# ---------------------------------------------------------------------------

Linear    = torch.nn.Linear
LayerNorm = torch.nn.LayerNorm


# ---------------------------------------------------------------------------
# 5.  make_graphed_callables — identity pass-through
# ---------------------------------------------------------------------------

def make_graphed_callables(*callables, **kwargs):
    """Return callable(s) unchanged (CUDA Graphs not required on ROCm shim)."""
    if len(callables) == 1:
        return callables[0]
    return callables


# ---------------------------------------------------------------------------
# 7.  __all__
# ---------------------------------------------------------------------------

__all__ = [
    "Linear",
    "LayerNorm",
    "RMSNorm",
    "DotProductAttention",
    "make_graphed_callables",
    "fp8_autocast",
    "fp8_model_init",
    "Float8Tensor",
]


# ---------------------------------------------------------------------------
# 6.  sys.modules registration
#     Must be last so that the module object is fully populated first.
# ---------------------------------------------------------------------------

_this = sys.modules[__name__]
for _key in [
    "transformer_engine",
    "transformer_engine.pytorch",
    "transformer_engine.pytorch.attention",
    "transformer_engine.common",
]:
    sys.modules[_key] = _this
