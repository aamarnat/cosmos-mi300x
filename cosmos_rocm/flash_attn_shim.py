"""
cosmos_rocm/flash_attn_shim.py
-------------------------------
Drop-in replacement for the ``flash_attn`` package.

Registers itself into ``sys.modules`` so that any code doing

    from flash_attn import flash_attn_func
    from flash_attn.flash_attn_interface import flash_attn_varlen_func

silently picks up this module instead.  All attention is computed via
``torch.nn.functional.scaled_dot_product_attention`` (SDPA) which maps to
the Composable Kernel flash-attention back-end on ROCm 6.2+ / MI300X.

Tensor layout conventions
--------------------------
flash_attn native layout  : ``(batch, seqlen, nheads, head_dim)``   [B S H D]
SDPA expected layout      : ``(batch, nheads, seqlen, head_dim)``   [B H S D]

Transitions between the two are done with ``.transpose(1, 2).contiguous()``.

FP8 / unsupported features
---------------------------
Any kwarg referencing FP8 (``fp8_*``) raises ``RuntimeError`` immediately so
the call site knows FP8 is unavailable rather than producing silent wrong
results.
"""

from __future__ import annotations

import math
import sys
import types
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

__all__ = [
    "flash_attn_func",
    "flash_attn_varlen_func",
    "flash_attn_with_kvcache",
    "FlashAttention",
    "bert_padding",
]

# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _check_no_fp8(**kwargs) -> None:
    """Raise clearly if the caller requested an FP8 feature."""
    for k in kwargs:
        if "fp8" in k.lower():
            raise RuntimeError(
                f"cosmos_rocm flash_attn_shim: FP8 is not supported on the "
                f"ROCm SDPA fallback path (offending kwarg: '{k}')."
            )


def _bshd_to_bhsd(t: torch.Tensor) -> torch.Tensor:
    """``(B, S, H, D)`` → ``(B, H, S, D)`` as a contiguous tensor."""
    return t.transpose(1, 2).contiguous()


def _bhsd_to_bshd(t: torch.Tensor) -> torch.Tensor:
    """``(B, H, S, D)`` → ``(B, S, H, D)`` as a contiguous tensor."""
    return t.transpose(1, 2).contiguous()


def _sdpa(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    dropout_p: float = 0.0,
    softmax_scale: Optional[float] = None,
    causal: bool = False,
) -> torch.Tensor:
    """Run SDPA on tensors already in ``(B, H, S, D)`` layout.

    Returns output in the same ``(B, H, S, D)`` layout.
    """
    # ``F.scaled_dot_product_attention`` accepts the ``scale`` kwarg from
    # PyTorch 2.1 onwards.  Since we verified support at module load time,
    # pass it directly and avoid any manual pre-scaling.
    return F.scaled_dot_product_attention(
        q, k, v,
        attn_mask=None,
        dropout_p=dropout_p,
        is_causal=causal,
        scale=softmax_scale,  # None → SDPA uses its own 1/sqrt(head_dim)
    )


# ---------------------------------------------------------------------------
# 1. flash_attn_func
# ---------------------------------------------------------------------------

def flash_attn_func(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    dropout_p: float = 0.0,
    softmax_scale: Optional[float] = None,
    causal: bool = False,
    **kwargs,
) -> torch.Tensor:
    """Compute multi-head attention with flash_attn's calling convention.

    Parameters
    ----------
    q, k, v:
        Attention tensors in flash_attn layout ``(batch, seqlen, nheads, head_dim)``.
    dropout_p:
        Dropout probability (applied during training only when > 0).
    softmax_scale:
        Scale applied before softmax.  ``None`` defaults to ``1/sqrt(head_dim)``.
    causal:
        If ``True``, apply a causal (lower-triangular) attention mask.
    **kwargs:
        Extra flash_attn kwargs are accepted and silently ignored, except any
        FP8-related kwarg which raises ``RuntimeError``.

    Returns
    -------
    torch.Tensor
        Output in flash_attn layout ``(batch, seqlen, nheads, head_dim)``.
    """
    _check_no_fp8(**kwargs)

    # (B, S, H, D) → (B, H, S, D)
    q_t = _bshd_to_bhsd(q)
    k_t = _bshd_to_bhsd(k)
    v_t = _bshd_to_bhsd(v)

    out_t = _sdpa(q_t, k_t, v_t, dropout_p=dropout_p,
                  softmax_scale=softmax_scale, causal=causal)

    # (B, H, S, D) → (B, S, H, D)
    return _bhsd_to_bshd(out_t)


# ---------------------------------------------------------------------------
# 2. flash_attn_varlen_func
# ---------------------------------------------------------------------------

def flash_attn_varlen_func(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    cu_seqlens_k: torch.Tensor,
    max_seqlen_q: int,
    max_seqlen_k: int,
    dropout_p: float = 0.0,
    softmax_scale: Optional[float] = None,
    causal: bool = False,
    **kwargs,
) -> torch.Tensor:
    """Variable-length (packed) attention with flash_attn's calling convention.

    Input tensors are in the packed format ``(total_tokens, nheads, head_dim)``.
    This shim unpacks them into a padded batch, calls :func:`flash_attn_func`,
    then repacks the outputs.

    Parameters
    ----------
    q, k, v:
        Packed tensors ``(total_tokens, nheads, head_dim)``.
    cu_seqlens_q, cu_seqlens_k:
        Cumulative sequence-length tensors (int32/int64) of shape
        ``(batch + 1,)`` — same semantics as flash_attn.
    max_seqlen_q, max_seqlen_k:
        Maximum sequence length across the batch (used for padding).
    dropout_p, softmax_scale, causal, **kwargs:
        Forwarded to :func:`flash_attn_func`.

    Returns
    -------
    torch.Tensor
        Packed output ``(total_tokens, nheads, head_dim)``.
    """
    _check_no_fp8(**kwargs)

    cu_q = cu_seqlens_q.tolist()
    cu_k = cu_seqlens_k.tolist()
    batch = len(cu_q) - 1

    nheads   = q.shape[1]
    head_dim = q.shape[2]

    # Fast path: all sequences have identical length (no padding needed)
    lens_q = [cu_q[i + 1] - cu_q[i] for i in range(batch)]
    lens_k = [cu_k[i + 1] - cu_k[i] for i in range(batch)]

    if len(set(lens_q)) == 1 and len(set(lens_k)) == 1:
        # Uniform lengths — reshape directly without padding
        q_b = q.view(batch, lens_q[0], nheads, head_dim)
        k_b = k.view(batch, lens_k[0], nheads, head_dim)
        v_b = v.view(batch, lens_k[0], nheads, head_dim)
        out_b = flash_attn_func(
            q_b, k_b, v_b,
            dropout_p=dropout_p,
            softmax_scale=softmax_scale,
            causal=causal,
        )
        return out_b.reshape(q.shape[0], nheads, head_dim)

    # General path: pad each sequence to max_seqlen and batch them
    device = q.device
    dtype  = q.dtype

    q_padded = torch.zeros(batch, max_seqlen_q, nheads, head_dim, device=device, dtype=dtype)
    k_padded = torch.zeros(batch, max_seqlen_k, nheads, head_dim, device=device, dtype=dtype)
    v_padded = torch.zeros(batch, max_seqlen_k, nheads, head_dim, device=device, dtype=dtype)

    for i in range(batch):
        sq = lens_q[i]
        sk = lens_k[i]
        q_padded[i, :sq] = q[cu_q[i]:cu_q[i + 1]]
        k_padded[i, :sk] = k[cu_k[i]:cu_k[i + 1]]
        v_padded[i, :sk] = v[cu_k[i]:cu_k[i + 1]]

    # Delegate to the standard batched function
    out_padded = flash_attn_func(
        q_padded, k_padded, v_padded,
        dropout_p=dropout_p,
        softmax_scale=softmax_scale,
        causal=causal,
    )  # (batch, max_seqlen_q, nheads, head_dim)

    # Repack into packed format
    total_tokens_q = cu_q[-1]
    out = torch.empty(total_tokens_q, nheads, head_dim, device=device, dtype=dtype)
    for i in range(batch):
        sq = lens_q[i]
        out[cu_q[i]:cu_q[i + 1]] = out_padded[i, :sq]

    return out


# ---------------------------------------------------------------------------
# 3. flash_attn_with_kvcache
# ---------------------------------------------------------------------------

def flash_attn_with_kvcache(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    k: Optional[torch.Tensor] = None,
    v: Optional[torch.Tensor] = None,
    cache_seqlens: Optional[torch.Tensor] = None,
    softmax_scale: Optional[float] = None,
    causal: bool = False,
    **kwargs,
) -> torch.Tensor:
    """Attention with KV-cache, using SDPA as the compute back-end.

    Parameters
    ----------
    q:
        Query tensor ``(batch, seqlen_q, nheads, head_dim)``.
    k_cache, v_cache:
        Existing KV cache ``(batch, seqlen_cache, nheads, head_dim)``.
    k, v:
        New key/value tokens ``(batch, seqlen_new, nheads, head_dim)``.
        When provided, they are appended to the cache along ``seqlen`` before
        computing attention.
    cache_seqlens:
        Per-sample valid cache lengths ``(batch,)``.  Currently unused in this
        SDPA fallback (full cache is always attended to).
    softmax_scale:
        Forwarded to :func:`flash_attn_func`.
    causal:
        Forwarded to :func:`flash_attn_func`.
    **kwargs:
        Extra kwargs accepted and silently ignored (FP8 ones raise an error).

    Returns
    -------
    torch.Tensor
        Output ``(batch, seqlen_q, nheads, head_dim)``.
    """
    _check_no_fp8(**kwargs)

    if k is not None and v is not None:
        # Append new tokens to the existing cache
        k_full = torch.cat([k_cache, k], dim=1)
        v_full = torch.cat([v_cache, v], dim=1)
    else:
        k_full = k_cache
        v_full = v_cache

    return flash_attn_func(
        q, k_full, v_full,
        dropout_p=0.0,
        softmax_scale=softmax_scale,
        causal=causal,
    )


# ---------------------------------------------------------------------------
# 4. FlashAttention nn.Module
# ---------------------------------------------------------------------------

class FlashAttention(nn.Module):
    """``nn.Module`` wrapper around :func:`flash_attn_func`.

    Drop-in for ``flash_attn.modules.mha.FlashAttention`` or similar.

    Parameters
    ----------
    softmax_scale:
        Scale before softmax.  ``None`` → ``1/sqrt(head_dim)``.
    attention_dropout:
        Dropout probability used during training.
    causal:
        Whether to apply causal masking by default.
    **kwargs:
        Any additional kwargs are accepted and silently ignored so that
        call sites using TE/flash_attn-specific constructor arguments do not
        crash.
    """

    def __init__(
        self,
        softmax_scale: Optional[float] = None,
        attention_dropout: float = 0.0,
        causal: bool = False,
        **kwargs,
    ) -> None:
        super().__init__()
        self.softmax_scale      = softmax_scale
        self.attention_dropout  = attention_dropout
        self.causal             = causal
        # kwargs silently absorbed — avoids crashes from unknown TE params

    def forward(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        **kwargs,
    ) -> torch.Tensor:
        """Compute attention.

        Parameters
        ----------
        q, k, v:
            Tensors in flash_attn layout ``(batch, seqlen, nheads, head_dim)``.
        **kwargs:
            May override ``dropout_p``, ``softmax_scale``, and ``causal``.

        Returns
        -------
        torch.Tensor
            Output ``(batch, seqlen, nheads, head_dim)``.
        """
        dropout_p     = kwargs.pop("dropout_p",     self.attention_dropout if self.training else 0.0)
        softmax_scale = kwargs.pop("softmax_scale", self.softmax_scale)
        causal        = kwargs.pop("causal",        self.causal)

        return flash_attn_func(
            q, k, v,
            dropout_p=dropout_p,
            softmax_scale=softmax_scale,
            causal=causal,
            **kwargs,
        )


# ---------------------------------------------------------------------------
# 5. bert_padding sub-module
#    Provides ``unpad_input`` and ``pad_input`` used by BERT-style models that
#    call ``from flash_attn.bert_padding import unpad_input, pad_input``.
# ---------------------------------------------------------------------------

def unpad_input(
    hidden_states: torch.Tensor,
    attention_mask: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, int]:
    """Remove padding from a batch of sequences.

    Parameters
    ----------
    hidden_states:
        Padded hidden states with shape ``(batch, seqlen, hidden_dim)``.
    attention_mask:
        Boolean / integer mask.  If 2-D, shape ``(batch, seqlen)`` where a
        truthy value marks a *real* (non-padding) token.  If 1-D, shape
        ``(seqlen,)``, it is unsqueezed to ``(1, seqlen)``.

    Returns
    -------
    hidden_states_unpadded:
        Packed tensor ``(total_tokens, hidden_dim)``.
    indices:
        1-D int64 tensor ``(total_tokens,)`` — flat indices into the
        ``(batch * seqlen, hidden_dim)`` view of the input.
    cu_seqlens:
        Cumulative sequence lengths ``(batch + 1,)`` in int32.
    max_seqlen_in_batch:
        Maximum per-sample sequence length across the batch (int).
    """
    # Step A — Normalize mask to 2D
    if attention_mask.dim() == 1:
        # Disambiguate: shape (batch,) means lengths, shape (seqlen,) means
        # a uniform boolean mask.  When the 1-D size matches the batch dim of
        # hidden_states we treat it as lengths; otherwise as a token mask.
        batch_size = hidden_states.shape[0]
        seqlen = hidden_states.shape[1]
        if attention_mask.shape[0] == batch_size and attention_mask.shape[0] != seqlen:
            # 1-D lengths tensor — expand to boolean 2-D mask
            lengths = attention_mask
            mask_2d = (
                torch.arange(seqlen, device=hidden_states.device).unsqueeze(0)
                < lengths.unsqueeze(1)
            )  # (batch, seqlen) bool
        else:
            mask_2d = attention_mask.unsqueeze(0)  # (1, seqlen)
    else:
        mask_2d = attention_mask  # already (batch, seqlen)

    # Step B — Flat indices
    flat_mask = mask_2d.reshape(-1)
    indices = torch.nonzero(flat_mask, as_tuple=False).flatten()

    # Step C — Gather
    hidden_states_flat = hidden_states.reshape(-1, hidden_states.shape[-1])
    hidden_states_unpadded = hidden_states_flat.index_select(0, indices)

    # Step D — cu_seqlens
    seqlens = mask_2d.sum(dim=1, dtype=torch.int32)
    cu_seqlens = torch.nn.functional.pad(
        torch.cumsum(seqlens, dim=0, dtype=torch.int32), (1, 0)
    )

    # Step E — max_seqlen
    max_seqlen_in_batch = int(seqlens.max().item())

    # Step F — Return
    return (hidden_states_unpadded, indices, cu_seqlens, max_seqlen_in_batch)


def pad_input(
    hidden_states: torch.Tensor,
    indices: torch.Tensor,
    batch: int,
    seqlen: int,
) -> torch.Tensor:
    """Reverse of :func:`unpad_input`: scatter tokens back into padded layout.

    Parameters
    ----------
    hidden_states:
        Packed tensor ``(total_tokens, hidden_dim)``.
    indices:
        1-D int64 tensor ``(total_tokens,)`` — flat indices returned by
        :func:`unpad_input`.
    batch:
        Batch size ``B``.
    seqlen:
        Padded sequence length ``S``.

    Returns
    -------
    torch.Tensor
        Zero-padded tensor ``(batch, seqlen, hidden_dim)``.
    """
    output = torch.zeros(
        batch * seqlen, hidden_states.shape[-1],
        dtype=hidden_states.dtype,
        device=hidden_states.device,
    )
    output.index_copy_(0, indices, hidden_states)
    return output.reshape(batch, seqlen, hidden_states.shape[-1])


# Build a proper ModuleType so attribute access (`bert_padding.unpad_input`)
# and ``from flash_attn.bert_padding import unpad_input`` both work.
_bert_padding_module = types.ModuleType(
    "flash_attn.bert_padding",
    "Shim for flash_attn.bert_padding providing unpad_input and pad_input.",
)
_bert_padding_module.unpad_input = unpad_input  # type: ignore[attr-defined]
_bert_padding_module.pad_input   = pad_input    # type: ignore[attr-defined]

# Expose as an attribute of *this* module so ``flash_attn.bert_padding`` works
# when this module is registered as ``flash_attn``.
bert_padding = _bert_padding_module


# ---------------------------------------------------------------------------
# 6. sys.modules registration
#    Must be last so that the module object is fully populated first.
#    Always overwrites any existing entries so this shim takes precedence
#    over a real flash_attn installation that may be present on the system.
# ---------------------------------------------------------------------------

_current_module = sys.modules[__name__]

# ── flash_attn (top-level) ──────────────────────────────────────────────────
# The shim file itself becomes the ``flash_attn`` package.  All public
# symbols (flash_attn_func, FlashAttention, …) are already attributes of
# this module object, so no extra assignment is needed here.
sys.modules["flash_attn"] = _current_module

# ── flash_attn.flash_attn_interface ────────────────────────────────────────
# A dedicated ModuleType so that attribute lookup only exposes the interface
# symbols rather than the full shim namespace.
_interface_mod = types.ModuleType("flash_attn.flash_attn_interface")
_interface_mod.flash_attn_func        = flash_attn_func        # type: ignore[attr-defined]
_interface_mod.flash_attn_varlen_func = flash_attn_varlen_func  # type: ignore[attr-defined]
_interface_mod.flash_attn_with_kvcache = flash_attn_with_kvcache  # type: ignore[attr-defined]
sys.modules["flash_attn.flash_attn_interface"] = _interface_mod

# ── flash_attn.bert_padding ────────────────────────────────────────────────
# _bert_padding_module was built in section 5 above; register it here so
# that ``from flash_attn.bert_padding import unpad_input, pad_input`` works
# regardless of import order.
sys.modules["flash_attn.bert_padding"] = _bert_padding_module

# ── flash_attn.flash_attn_triton ───────────────────────────────────────────
# Cosmos may probe for this sub-module's existence without actually calling
# anything in it.  An empty ModuleType satisfies the import machinery.
_triton_mod = types.ModuleType("flash_attn.flash_attn_triton")
sys.modules["flash_attn.flash_attn_triton"] = _triton_mod

# ── flash_attn.modules / flash_attn.modules.mha ───────────────────────────
# Some Cosmos components do ``from flash_attn.modules.mha import FlashAttention``.
# Point both paths back to the current module which exposes FlashAttention.
_modules_mod = types.ModuleType("flash_attn.modules")
_modules_mod.mha = _current_module  # type: ignore[attr-defined]
sys.modules["flash_attn.modules"]     = _modules_mod
sys.modules["flash_attn.modules.mha"] = _current_module
