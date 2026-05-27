"""patches/flash_attn_patch.py — SDPA shim for flash_attn.

Call ``patch_flash_attn()`` early; when the real package is absent a shim
backed by torch SDPA is injected into sys.modules transparently.
"""
from __future__ import annotations
import math, sys, types
from typing import List, Optional
import torch, torch.nn.functional as F


def _require_sdpa() -> None:
    if not hasattr(F, "scaled_dot_product_attention"):
        raise RuntimeError(
            "torch.nn.functional.scaled_dot_product_attention is unavailable. "
            "Upgrade PyTorch to >=2.0 for the flash_attn SDPA shim. "
            "Silent fallback is not permitted.")


def _to3(t: torch.Tensor, B: int, H: int) -> torch.Tensor:
    """(B,S,H,D) → (B*H,S,D) as needed by 3-D SDPA."""
    return t.permute(0, 2, 1, 3).reshape(B * H, t.shape[1], t.shape[3])


def _from3(t: torch.Tensor, B: int, H: int) -> torch.Tensor:
    """(B*H,S,D) → (B,S,H,D)."""
    return t.reshape(B, H, t.shape[1], t.shape[2]).permute(0, 2, 1, 3)


def _sdpa(q, k, v, scale, dp, is_causal, mask=None):
    """Invoke SDPA, falling back if the *scale* kwarg is unavailable (PT 2.0)."""
    dp = dp if q.requires_grad else 0.0
    try:
        return F.scaled_dot_product_attention(
            q, k, v, attn_mask=mask, dropout_p=dp, is_causal=is_causal, scale=scale)
    except TypeError:                       # PyTorch 2.0 has no *scale*
        q = q * (scale * math.sqrt(q.shape[-1]))
        return F.scaled_dot_product_attention(
            q, k, v, attn_mask=mask, dropout_p=dp, is_causal=is_causal)


def flash_attn_func(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor,
    dropout_p: float = 0.0, softmax_scale: Optional[float] = None,
    causal: bool = False, *_a, **_kw,
) -> torch.Tensor:
    """SDPA drop-in for ``flash_attn.flash_attn_func``.

    Why this patch is needed: flash-attention ships a native CUDA kernel
    unavailable in CPU-only or certain ROCm builds.  This fallback reshapes
    Q/K/V from (batch, seqlen, nheads, headdim) → (batch*nheads, seqlen,
    headdim), delegates to ``torch.nn.functional.scaled_dot_product_attention``
    (numerically equivalent to SDPA on CPU reference), then reshapes back.
    """
    _require_sdpa()
    B, _S, H, D = q.shape
    scale = softmax_scale or 1.0 / math.sqrt(D)
    out = _sdpa(_to3(q, B, H), _to3(k, B, H), _to3(v, B, H),
                scale=scale, dp=dropout_p, is_causal=causal)
    return _from3(out, B, H)


def flash_attn_varlen_func(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor,
    cu_seqlens_q: torch.Tensor, cu_seqlens_k: torch.Tensor,
    max_seqlen_q: int, max_seqlen_k: int,
    dropout_p: float = 0.0, softmax_scale: Optional[float] = None,
    causal: bool = False, *_a, **_kw,
) -> torch.Tensor:
    """SDPA drop-in for ``flash_attn.flash_attn_varlen_func``.

    Why this patch is needed: the CSR-packed variable-length flash-attention
    kernel is GPU-specific.  This shim unpacks cu_seqlens into a zero-padded
    batch, builds an additive −inf mask for padding (and optional causal)
    positions, reshapes Q/K/V from (batch, seqlen, nheads, headdim) →
    (batch*nheads, seqlen, headdim) for SDPA, then re-packs.  Numerically
    equivalent to SDPA on CPU reference; no silent failures permitted.
    """
    _require_sdpa()
    H, D = q.shape[1], q.shape[2]
    B = cu_seqlens_q.shape[0] - 1
    dev, dt = q.device, q.dtype
    scale = softmax_scale or 1.0 / math.sqrt(D)
    Sq, Sk = max_seqlen_q, max_seqlen_k

    # Unpack CSR → zero-padded (B, max_seqlen, H, D)
    q_p = q.new_zeros(B, Sq, H, D)
    k_p = k.new_zeros(B, Sk, H, D)
    v_p = v.new_zeros(B, Sk, H, D)
    amask = q.new_zeros(B, 1, 1, Sk)           # 0 = attend, -inf = ignore
    for i in range(B):
        sq = int(cu_seqlens_q[i+1] - cu_seqlens_q[i])
        sk = int(cu_seqlens_k[i+1] - cu_seqlens_k[i])
        q_p[i, :sq] = q[cu_seqlens_q[i]:cu_seqlens_q[i+1]]
        k_p[i, :sk] = k[cu_seqlens_k[i]:cu_seqlens_k[i+1]]
        v_p[i, :sk] = v[cu_seqlens_k[i]:cu_seqlens_k[i+1]]
        if sk < Sk:
            amask[i, 0, 0, sk:] = float("-inf")
    if causal:
        qi = torch.arange(Sq, device=dev)
        ki = torch.arange(Sk, device=dev)
        causal_m = torch.where(qi[:, None] < ki[None, :],
                               torch.tensor(float("-inf"), device=dev, dtype=dt),
                               torch.tensor(0.0, device=dev, dtype=dt))
        amask = amask + causal_m[None, None]

    # Reshape mask to (B*H, Sq, Sk) for 3-D SDPA
    amask = amask.expand(B, H, Sq, Sk).reshape(B * H, Sq, Sk)
    out = _sdpa(_to3(q_p, B, H), _to3(k_p, B, H), _to3(v_p, B, H),
                scale=scale, dp=dropout_p, is_causal=False, mask=amask)
    out_p = _from3(out, B, H)

    result = q.new_zeros(q.shape[0], H, D)
    for i in range(B):
        sq = int(cu_seqlens_q[i+1] - cu_seqlens_q[i])
        result[cu_seqlens_q[i]:cu_seqlens_q[i+1]] = out_p[i, :sq]
    return result


def patch_flash_attn() -> List[str]:
    """Install flash_attn SDPA shim when the real package is absent.

    Returns list of strings describing what was patched.
    Raises ``RuntimeError`` if flash_attn is absent AND SDPA is unavailable.
    """
    try:
        import flash_attn as _fa  # noqa: F401
        return ["flash_attn: real package present — no patch applied"]
    except ImportError:
        pass
    _require_sdpa()

    shim = types.ModuleType("flash_attn")
    shim.__doc__     = "Shim: flash_attn backed by torch SDPA."
    shim.__package__ = "flash_attn"
    shim.__path__    = []
    shim.flash_attn_func        = flash_attn_func
    shim.flash_attn_varlen_func = flash_attn_varlen_func

    iface = types.ModuleType("flash_attn.flash_attn_interface")
    iface.__doc__     = "Shim: flash_attn_interface backed by torch SDPA."
    iface.__package__ = "flash_attn"
    iface.flash_attn_func        = flash_attn_func
    iface.flash_attn_varlen_func = flash_attn_varlen_func
    shim.flash_attn_interface    = iface

    sys.modules["flash_attn"] = shim
    sys.modules["flash_attn.flash_attn_interface"] = iface
    return ["flash_attn → SDPA shim (flash_attn_func, flash_attn_varlen_func)",
            "flash_attn.flash_attn_interface → SDPA shim"]
