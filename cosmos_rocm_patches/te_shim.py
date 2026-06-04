"""
cosmos_rocm_patches/te_shim.py
==============================
Pure-PyTorch operator-fallback replacements for transformer_engine classes.

Incompatibility: ImportError: No module named 'transformer_engine'
Reason: transformer_engine (NVIDIA) has no ROCm/HIP support; it requires CUDA-specific
        libraries (cuDNN, cuBLAS FP8 extensions) that have no HIP equivalents.
Resolution: This shim provides pure-PyTorch operator fallbacks (not full kernel rewrites).
Tested with: ROCm 6.3.x, HIP 6.3, PyTorch 2.6.x+rocm6.3

Usage: Call ``install_te_shim()`` **before** any import that touches transformer_engine.
This injects a fake ``transformer_engine`` / ``transformer_engine.pytorch`` /
``transformer_engine.pytorch.attention`` module tree into ``sys.modules`` so that
every ``import transformer_engine`` in model code resolves to the pure-PyTorch
classes below.
"""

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
    """Root-Mean-Square Layer Normalization (pure PyTorch fallback)."""

    def __init__(self, hidden_size, eps=1e-6, **kwargs):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(hidden_size))

    def forward(self, x):
        variance = x.pow(2).mean(-1, keepdim=True)
        x = x * torch.rsqrt(variance + self.eps)
        return self.weight * x


# ---------------------------------------------------------------------------
# LayerNorm
# ---------------------------------------------------------------------------

class LayerNorm(nn.LayerNorm):
    """Thin wrapper around ``nn.LayerNorm`` that silently drops TE-specific kwargs."""

    def __init__(self, hidden_size, eps=1e-5, **kwargs):
        super().__init__(hidden_size, eps=eps)


# ---------------------------------------------------------------------------
# Linear
# ---------------------------------------------------------------------------

class Linear(nn.Linear):
    """Thin wrapper around ``nn.Linear`` that silently drops TE-specific kwargs.

    TE's Linear accepts kwargs such as ``init_method``, ``params_dtype``,
    ``return_bias``, ``sequence_parallel``, etc.  We keep only ``bias`` and
    discard the rest.
    """

    def __init__(self, in_features, out_features, bias=True, **kwargs):
        super().__init__(in_features, out_features, bias=bias)


# ---------------------------------------------------------------------------
# DotProductAttention
# ---------------------------------------------------------------------------

class DotProductAttention(nn.Module):
    """Dot-product attention via ``F.scaled_dot_product_attention``.

    On ROCm, PyTorch dispatches SDPA to Composable Kernel (CK) flash-attention
    kernels automatically, so no additional dependencies are required.
    """

    def __init__(self, num_attention_heads, kv_channels, attention_dropout=0.0, **kwargs):
        super().__init__()
        self.attention_dropout = attention_dropout

    def forward(self, q, k, v, attn_mask=None):
        return F.scaled_dot_product_attention(
            q, k, v,
            attn_mask=attn_mask,
            dropout_p=self.attention_dropout if self.training else 0.0,
        )


# ---------------------------------------------------------------------------
# fp8_autocast
# ---------------------------------------------------------------------------

@contextmanager
def fp8_autocast(**kwargs):
    """No-op FP8 autocast context manager.

    FP8 is not supported on current ROCm hardware; this silently skips the
    FP8 path so that code guarded by ``with fp8_autocast(enabled=True):``
    continues to run in the default precision.
    """
    yield


# ---------------------------------------------------------------------------
# install_te_shim
# ---------------------------------------------------------------------------

def install_te_shim():
    """Inject a fake ``transformer_engine`` module tree into ``sys.modules``.

    After this call, any subsequent::

        import transformer_engine as te
        from transformer_engine.pytorch import RMSNorm

    will resolve to the pure-PyTorch shims defined in this file.
    """
    # --- transformer_engine (top-level) ------------------------------------
    te_mod = types.ModuleType("transformer_engine")
    te_mod.__package__ = "transformer_engine"
    te_mod.__path__ = []

    # --- transformer_engine.pytorch ----------------------------------------
    te_pt_mod = types.ModuleType("transformer_engine.pytorch")
    te_pt_mod.__package__ = "transformer_engine.pytorch"
    te_pt_mod.__path__ = []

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
    sys.modules["transformer_engine"] = te_mod
    sys.modules["transformer_engine.pytorch"] = te_pt_mod
    sys.modules["transformer_engine.pytorch.attention"] = te_pt_attn_mod

    print("[te_shim] transformer_engine replaced with pure-PyTorch fallback")
