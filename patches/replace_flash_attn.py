import math
import sys
import types

import torch
import torch.nn as nn
import torch.nn.functional as F


def flash_attn_func(q, k, v, dropout_p=0.0, softmax_scale=None, causal=False):
    """
    Drop-in replacement for ``flash_attn.flash_attn_func`` backed by
    PyTorch's ``F.scaled_dot_product_attention`` (SDPA).

    Parameters
    ----------
    q : Tensor
        Query tensor of shape ``(B, S_q, H, D)``.
    k : Tensor
        Key tensor of shape ``(B, S_kv, H, D)``.
    v : Tensor
        Value tensor of shape ``(B, S_kv, H, D)``.
    dropout_p : float
        Dropout probability (applied only during training by the caller).
    softmax_scale : float or None
        Scaling factor for the dot products.  ``None`` defaults to
        ``1 / sqrt(D)``.
    causal : bool
        Whether to apply a causal (lower-triangular) attention mask.

    Returns
    -------
    Tensor
        Attention output of shape ``(B, S_q, H, D)``.
    """
    # SDPA expects (B, H, S, D) — the original flash_attn uses (B, S, H, D).
    q = q.transpose(1, 2)  # (B, S, H, D) -> (B, H, S, D)
    k = k.transpose(1, 2)
    v = v.transpose(1, 2)

    out = F.scaled_dot_product_attention(
        q, k, v,
        attn_mask=None,
        dropout_p=dropout_p,
        is_causal=causal,
        scale=softmax_scale,
    )

    # Transpose back: (B, H, S, D) -> (B, S, H, D)
    return out.transpose(1, 2)


class FlashSelfAttention(nn.Module):
    """
    Drop-in replacement for ``flash_attn.modules.mha.FlashSelfAttention``
    using PyTorch's ``F.scaled_dot_product_attention`` (SDPA).

    Supports two calling conventions in ``forward()``:
      1. A single ``qkv`` tensor of shape ``(B, S, 3, H, D)`` — the three
         components are split along dim 2 into q, k, v internally.
      2. Separate ``q``, ``k``, ``v`` tensors each of shape ``(B, S, H, D)``.

    All extra kwargs passed to ``__init__`` are silently ignored for
    compatibility with code that forwards TE- or library-specific options.
    """

    def __init__(self, causal=False, softmax_scale=None, attention_dropout=0.0, **kwargs):
        # Silently ignore all extra kwargs.
        super().__init__()
        self.causal = causal
        self.softmax_scale = softmax_scale
        self.dropout_p = attention_dropout

    def forward(self, qkv=None, q=None, k=None, v=None, **kwargs):
        """
        Parameters
        ----------
        qkv : Tensor, optional
            Shape ``(B, S, 3, H, D)``. When provided, ``q``/``k``/``v`` are
            derived from this tensor by unbinding along dim 2.
        q, k, v : Tensor, optional
            Each of shape ``(B, S, H, D)``. Used when ``qkv`` is not given.
        **kwargs
            Extra arguments are silently ignored.

        Returns
        -------
        Tensor
            Attention output of shape ``(B, S, H, D)``.
        """
        if qkv is not None:
            q, k, v = qkv.unbind(dim=2)
        return flash_attn_func(
            q, k, v,
            dropout_p=self.dropout_p if self.training else 0.0,
            softmax_scale=self.softmax_scale,
            causal=self.causal,
        )


class FlashCrossAttention(nn.Module):
    """
    Drop-in replacement for ``flash_attn.modules.mha.FlashCrossAttention``
    using PyTorch's ``F.scaled_dot_product_attention`` (SDPA).

    Always expects separate ``q``, ``k``, ``v`` tensors of shape
    ``(B, S, H, D)``; there is no combined ``qkv`` path (queries typically
    come from a different sequence than keys/values in cross-attention).

    All extra kwargs passed to ``__init__`` are silently ignored for
    compatibility with code that forwards TE- or library-specific options.
    """

    def __init__(self, causal=False, softmax_scale=None, attention_dropout=0.0, **kwargs):
        # Silently ignore all extra kwargs.
        super().__init__()
        self.causal = causal
        self.softmax_scale = softmax_scale
        self.dropout_p = attention_dropout

    def forward(self, q, k, v, **kwargs):
        """
        Parameters
        ----------
        q : Tensor
            Query tensor of shape ``(B, S_q, H, D)``.
        k : Tensor
            Key tensor of shape ``(B, S_kv, H, D)``.
        v : Tensor
            Value tensor of shape ``(B, S_kv, H, D)``.
        **kwargs
            Extra arguments are silently ignored.

        Returns
        -------
        Tensor
            Attention output of shape ``(B, S_q, H, D)``.
        """
        return flash_attn_func(
            q, k, v,
            dropout_p=self.dropout_p if self.training else 0.0,
            softmax_scale=self.softmax_scale,
            causal=self.causal,
        )


# ---------------------------------------------------------------------------
# flash_attn_varlen_func — variable-length (packed) attention
# ---------------------------------------------------------------------------

def flash_attn_varlen_func(
    q,
    k,
    v,
    cu_seqlens_q,
    cu_seqlens_k,
    max_seqlen_q,
    max_seqlen_k,
    dropout_p=0.0,
    softmax_scale=None,
    causal=False,
    **kwargs,
):
    """
    Drop-in replacement for ``flash_attn.flash_attn_interface.flash_attn_varlen_func``
    backed by PyTorch's ``F.scaled_dot_product_attention`` (SDPA).

    The real flash_attn_varlen_func works on *packed* (concatenated) sequences
    described by ``cu_seqlens`` prefix-sum arrays.  This shim unpacks each
    sequence, runs standard SDPA (with a causal mask when requested), and
    re-packs the outputs — preserving the interface while avoiding the flash-attn
    CUDA extension.

    Parameters
    ----------
    q, k, v : Tensor
        Packed tensors of shape ``(total_tokens, num_heads, head_dim)``.
    cu_seqlens_q : Tensor[int32]
        Cumulative sequence lengths for queries; shape ``(batch + 1,)``.
    cu_seqlens_k : Tensor[int32]
        Cumulative sequence lengths for keys/values; shape ``(batch + 1,)``.
    max_seqlen_q : int
        Maximum query sequence length in the batch.
    max_seqlen_k : int
        Maximum key/value sequence length in the batch.
    dropout_p : float
        Dropout probability (ignored when not training).
    softmax_scale : float or None
        Defaults to ``1 / sqrt(head_dim)``.
    causal : bool
        Apply a causal (lower-triangular) mask.
    **kwargs
        Extra arguments are silently ignored for compatibility.

    Returns
    -------
    Tensor
        Attention output of shape ``(total_tokens, num_heads, head_dim)``.
    """
    batch_size = cu_seqlens_q.shape[0] - 1
    outputs = []

    cu_q = cu_seqlens_q.tolist()
    cu_k = cu_seqlens_k.tolist()

    for i in range(batch_size):
        qi = q[cu_q[i]: cu_q[i + 1]]  # (sq, H, D)
        ki = k[cu_k[i]: cu_k[i + 1]]  # (sk, H, D)
        vi = v[cu_k[i]: cu_k[i + 1]]  # (sk, H, D)

        # SDPA expects (B, H, S, D) — add batch dim and transpose
        qi = qi.unsqueeze(0).transpose(1, 2)  # (1, H, sq, D)
        ki = ki.unsqueeze(0).transpose(1, 2)  # (1, H, sk, D)
        vi = vi.unsqueeze(0).transpose(1, 2)  # (1, H, sk, D)

        out_i = F.scaled_dot_product_attention(
            qi, ki, vi,
            attn_mask=None,
            dropout_p=dropout_p,
            is_causal=causal,
            scale=softmax_scale,
        )  # (1, H, sq, D)

        # Transpose back and remove batch dim: (sq, H, D)
        out_i = out_i.transpose(1, 2).squeeze(0)
        outputs.append(out_i)

    return torch.cat(outputs, dim=0)


# ---------------------------------------------------------------------------
# install_flash_attn_shim — inject fake flash_attn into sys.modules
# ---------------------------------------------------------------------------

def install_flash_attn_shim() -> None:
    """
    Inject fake ``flash_attn`` and ``flash_attn.flash_attn_interface`` entries
    into ``sys.modules`` so that any bare ``import flash_attn`` statement
    resolves without the real CUDA extension being installed.

    The function is **idempotent**: calling it multiple times is safe.
    """
    # --- flash_attn.flash_attn_interface --------------------------------------
    iface_mod = sys.modules.get("flash_attn.flash_attn_interface")
    if iface_mod is None:
        iface_mod = types.ModuleType("flash_attn.flash_attn_interface")
    iface_mod.flash_attn_varlen_func = flash_attn_varlen_func
    sys.modules["flash_attn.flash_attn_interface"] = iface_mod

    # --- flash_attn (top-level) -----------------------------------------------
    fa_mod = sys.modules.get("flash_attn")
    if fa_mod is None:
        fa_mod = types.ModuleType("flash_attn")
    fa_mod.flash_attn_func = flash_attn_func
    fa_mod.flash_attn_varlen_func = flash_attn_varlen_func
    fa_mod.flash_attn_interface = iface_mod
    sys.modules["flash_attn"] = fa_mod
