import math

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
