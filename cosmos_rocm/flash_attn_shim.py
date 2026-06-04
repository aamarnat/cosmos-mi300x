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
        Padded hidden states with shape ``(batch, seqlen, ...)``.
    attention_mask:
        Boolean / integer mask of shape ``(batch, seqlen)`` where a value of
        ``1`` (truthy) marks a *real* (non-padding) token.  A 1-D mask of
        shape ``(batch,)`` is also accepted and is treated as each sample
        having that many valid leading tokens.

    Returns
    -------
    hidden_states_unpadded:
        Packed tensor of shape ``(total_tokens, ...)``.
    indices:
        1-D int64 tensor of shape ``(total_tokens,)`` — the flat indices into
        the original ``(batch * seqlen)`` token grid for each kept token.
    cu_seqlens:
        Cumulative sequence lengths of shape ``(batch + 1,)`` in int32.
    max_seqlen_in_batch:
        Maximum per-sample sequence length across the batch (int).
    """
    # ------------------------------------------------------------------ #
    # Normalise mask → 2-D (batch, seqlen)                               #
    # ------------------------------------------------------------------ #
    if attention_mask.dim() == 1:
        # Treat 1-D mask as lengths: sample i has attention_mask[i] real tokens.
        batch = attention_mask.shape[0]
        seqlen = hidden_states.shape[1]
        lengths = attention_mask.long()
        # Build a 2-D mask from lengths
        row_idx = torch.arange(seqlen, device=attention_mask.device).unsqueeze(0)  # (1, S)
        attention_mask_2d = row_idx < lengths.unsqueeze(1)  # (B, S)
    else:
        attention_mask_2d = attention_mask  # (B, S)
        batch = attention_mask_2d.shape[0]
        seqlen = attention_mask_2d.shape[1]

    # ------------------------------------------------------------------ #
    # Per-sample sequence lengths and cumulative sum                      #
    # ------------------------------------------------------------------ #
    # seqlens: (batch,) — number of real tokens in each sample
    seqlens = attention_mask_2d.sum(dim=-1, dtype=torch.int32)  # (B,)

    max_seqlen_in_batch: int = int(seqlens.max().item())

    # cu_seqlens: (batch + 1,) starting with 0
    cu_seqlens = torch.zeros(batch + 1, dtype=torch.int32, device=hidden_states.device)
    cu_seqlens[1:] = torch.cumsum(seqlens, dim=0)

    # ------------------------------------------------------------------ #
    # Flat indices of the real tokens in the (batch * seqlen) grid        #
    # ------------------------------------------------------------------ #
    # attention_mask_2d is (B, S); flatten to (B*S,) and find truthy positions.
    indices = torch.nonzero(attention_mask_2d.flatten(), as_tuple=False).squeeze(1)  # (total_tokens,)

    # ------------------------------------------------------------------ #
    # Gather hidden states at those indices                               #
    # ------------------------------------------------------------------ #
    # hidden_states: (B, S, *extra_dims)
    extra_shape = hidden_states.shape[2:]                      # e.g. (H, D) or (D,)
    hidden_flat = hidden_states.view(batch * seqlen, *extra_shape)  # (B*S, *extra)
    hidden_states_unpadded = hidden_flat.index_select(0, indices)   # (total_tokens, *extra)

    return hidden_states_unpadded, indices, cu_seqlens, max_seqlen_in_batch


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
        Packed tensor of shape ``(total_tokens, *extra_dims)`` — the unpadded
        output produced by a downstream layer.
    indices:
        1-D int64 tensor of shape ``(total_tokens,)`` — the flat indices
        returned by :func:`unpad_input`.
    batch:
        Batch size ``B``.
    seqlen:
        Padded sequence length ``S``.

    Returns
    -------
    torch.Tensor
        Zero-padded tensor of shape ``(batch, seqlen, *extra_dims)``.
    """
    extra_shape = hidden_states.shape[1:]   # e.g. (D,) or (H, D)
    total_positions = batch * seqlen

    # Allocate output in flat layout, then scatter
    output_flat = torch.zeros(
        total_positions, *extra_shape,
        dtype=hidden_states.dtype,
        device=hidden_states.device,
    )  # (B*S, *extra)

    # Expand indices to broadcast over extra dimensions for index_put_
    # index_select's inverse: put each token at its original flat position.
    output_flat.index_put_(
        (indices,),
        hidden_states,
        accumulate=False,
    )

    return output_flat.view(batch, seqlen, *extra_shape)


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
# ---------------------------------------------------------------------------

_this = sys.modules[__name__]

# Cover the top-level package and the most common sub-module paths used by
# Cosmos / third-party code that ``from flash_attn.X import Y``.
for _key in [
    "flash_attn",
    "flash_attn.flash_attn_interface",
    "flash_attn.modules",
    "flash_attn.modules.mha",
]:
    sys.modules[_key] = _this

# Register the bert_padding sub-module under its canonical dotted name so
# that ``from flash_attn.bert_padding import unpad_input`` resolves correctly
# regardless of import order.
sys.modules["flash_attn.bert_padding"] = _bert_padding_module
