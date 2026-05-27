"""patches/flash_attn_patch.py — SDPA shim for flash_attn.

Call patch_flash_attn() at process start; if the real flash_attn package is
absent the shim is injected into sys.modules so downstream imports receive a
working implementation backed by torch.nn.functional.scaled_dot_product_attention.
"""
from __future__ import annotations
import math, sys, types
from typing import Optional
import torch
import torch.nn.functional as F

def _require_sdpa() -> None:
    if not hasattr(F, "scaled_dot_product_attention"):
        raise RuntimeError(
            "torch.nn.functional.scaled_dot_product_attention is unavailable. "
            "Upgrade PyTorch to ≥2.0 to use the flash_attn SDPA shim. "
            "Silent fallback is not permitted."
        )

def flash_attn_func(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor,
    dropout_p: float = 0.0,
    softmax_scale: Optional[float] = None,
    causal: bool = False,
    *args, **kwargs,
) -> torch.Tensor:
    """SDPA shim for flash_attn_func — delegates to torch.nn.functional.scaled_dot_product_attention.

    Why this patch exists: flash-attention requires a native CUDA/ROCm kernel
    unavailable in CPU-only or certain ROCm environments. SDPA is numerically
    equivalent on a CPU reference and needs no native build beyond PyTorch ≥2.0.

    Q/K/V layout in:  (batch, seqlen, nheads, headdim)
    Q/K/V layout out: (batch, seqlen, nheads, headdim)
    """
    _require_sdpa()
    scale = softmax_scale or (1.0 / math.sqrt(q.shape[-1]))
    # (B,S,H,D) → (B,H,S,D) for SDPA, then back
    q, k, v = q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)
    out = F.scaled_dot_product_attention(
        q, k, v,
        dropout_p=dropout_p if torch.is_grad_enabled() else 0.0,
        scale=scale, is_causal=causal,
    )
    return out.transpose(1, 2)

def flash_attn_varlen_func(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor,
    cu_seqlens_q: torch.Tensor, cu_seqlens_k: torch.Tensor,
    max_seqlen_q: int, max_seqlen_k: int,
    dropout_p: float = 0.0,
    softmax_scale: Optional[float] = None,
    causal: bool = False,
    *args, **kwargs,
) -> torch.Tensor:
    """SDPA shim for flash_attn_varlen_func — delegates to torch SDPA.

    Why this patch exists: flash-attention's CSR-packed variable-length kernel
    is GPU-specific. This shim unpacks cu_seqlens into a zero-padded batch,
    builds an additive −∞ mask for padding (and causal) positions, runs SDPA,
    then re-packs the result. Output is numerically equivalent to SDPA on a
    CPU reference; no silent failures are permitted.

    Q/K/V in:  packed (total_tokens, nheads, headdim) with cu_seqlens offsets.
    Output:    packed (total_q,      nheads, headdim).
    """
    _require_sdpa()
    nheads, headdim = q.shape[1], q.shape[2]
    batch  = cu_seqlens_q.shape[0] - 1
    device, dtype = q.device, q.dtype
    scale  = softmax_scale or (1.0 / math.sqrt(headdim))

    # unpack CSR → zero-padded (B, max_seqlen, H, D)
    q_pad = q.new_zeros(batch, max_seqlen_q, nheads, headdim)
    k_pad = k.new_zeros(batch, max_seqlen_k, nheads, headdim)
    v_pad = v.new_zeros(batch, max_seqlen_k, nheads, headdim)
    # additive attention mask: (B, 1, 1, Sk); 0 = keep, −∞ = ignore
    amask = q.new_zeros(batch, 1, 1, max_seqlen_k)
    for i in range(batch):
        sq = int(cu_seqlens_q[i + 1] - cu_seqlens_q[i])
        sk = int(cu_seqlens_k[i + 1] - cu_seqlens_k[i])
        q_pad[i, :sq] = q[cu_seqlens_q[i] : cu_seqlens_q[i + 1]]
        k_pad[i, :sk] = k[cu_seqlens_k[i] : cu_seqlens_k[i + 1]]
        v_pad[i, :sk] = v[cu_seqlens_k[i] : cu_seqlens_k[i + 1]]
        if sk < max_seqlen_k:
            amask[i, 0, 0, sk:] = float("-inf")

    if causal:
        # future positions: qi < ki  →  (Sq, Sk) upper-triangular offset by 1
        qi = torch.arange(max_seqlen_q, device=device)
        ki = torch.arange(max_seqlen_k, device=device)
        causal_add = torch.where(qi[:, None] < ki[None, :],
                                 torch.tensor(float("-inf"), device=device, dtype=dtype),
                                 torch.tensor(0.0,           device=device, dtype=dtype))
        amask = amask + causal_add[None, None, :, :]   # broadcast over B,H

    # SDPA in (B,H,S,D) layout
    out_t = F.scaled_dot_product_attention(
        q_pad.transpose(1, 2), k_pad.transpose(1, 2), v_pad.transpose(1, 2),
        attn_mask=amask,
        dropout_p=dropout_p if torch.is_grad_enabled() else 0.0,
        scale=scale, is_causal=False,   # causal encoded in amask above
    )
    out_pad = out_t.transpose(1, 2)   # (B, Sq, H, D)

    # re-pack → (total_q, H, D)
    out = q.new_zeros(q.shape[0], nheads, headdim)
    for i in range(batch):
        sq = int(cu_seqlens_q[i + 1] - cu_seqlens_q[i])
        out[cu_seqlens_q[i] : cu_seqlens_q[i + 1]] = out_pad[i, :sq]
    return out

def patch_flash_attn() -> list[str]:
    """Install a flash_attn SDPA shim when the real package is absent.

    Tries ``import flash_attn``; returns immediately if it succeeds. Otherwise
    constructs shim ModuleType objects and registers them under
    ``sys.modules['flash_attn']`` and ``sys.modules['flash_attn.flash_attn_interface']``.

    Returns: list of strings describing what was patched (or a no-op message).
    Raises:  RuntimeError if flash_attn is absent AND torch SDPA is unavailable.
    """
    try:
        import flash_attn  # noqa: F401
        return ["flash_attn: real package present — no patch applied"]
    except ImportError:
        pass

    _require_sdpa()   # fail fast; never silently corrupt downstream state

    shim           = types.ModuleType("flash_attn")
    shim.__doc__   = "Shim: flash_attn ops delegated to torch SDPA."
    shim.flash_attn_func        = flash_attn_func
    shim.flash_attn_varlen_func = flash_attn_varlen_func

    iface          = types.ModuleType("flash_attn.flash_attn_interface")
    iface.__doc__  = "Shim: flash_attn_interface ops delegated to torch SDPA."
    iface.flash_attn_func        = flash_attn_func
    iface.flash_attn_varlen_func = flash_attn_varlen_func
    shim.flash_attn_interface    = iface

    sys.modules["flash_attn"]                      = shim
    sys.modules["flash_attn.flash_attn_interface"] = iface

    return [
        "flash_attn: SDPA shim installed — flash_attn_func, flash_attn_varlen_func",
        "flash_attn.flash_attn_interface: SDPA shim installed — "
        "flash_attn_func, flash_attn_varlen_func",
    ]
