import torch.nn as nn
from flash_attn import flash_attn_func


class FlashSelfAttention(nn.Module):
    """
    Drop-in replacement for flash_attn.modules.mha.FlashSelfAttention.

    Supports two calling conventions in forward():
      1. A single ``qkv`` tensor of shape ``(B, S, 3, H, D)`` — the three
         heads are split along dim 2 into q, k, v internally.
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
    Drop-in replacement for flash_attn.modules.mha.FlashCrossAttention.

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
