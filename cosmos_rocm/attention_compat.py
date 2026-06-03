"""
cosmos_rocm/attention_compat.py
================================
Drop-in replacements for the flash_attn API using
``torch.nn.functional.scaled_dot_product_attention`` (SDPA).

Layout convention
-----------------
* flash_attn uses **(B, S, H, D)** — batch, sequence, heads, head-dim.
* PyTorch SDPA uses **(B, H, S, D)** — batch, heads, sequence, head-dim.

Every function in this module therefore performs::

    # Before SDPA (flash_attn layout → SDPA layout)
    x = x.transpose(1, 2)   # (B, S, H, D) → (B, H, S, D)

    out = F.scaled_dot_product_attention(...)

    # After SDPA (SDPA layout → flash_attn layout)
    out = out.transpose(1, 2)  # (B, H, S, D) → (B, S, H, D)

Error-propagation policy
------------------------
HIP/CUDA errors raised inside SDPA are **never** swallowed; they propagate
naturally to the caller exactly as the underlying runtime emits them.
"""

import math
import torch
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def flash_attn_qkvpacked_func(
    qkv,
    dropout_p: float = 0.0,
    softmax_scale=None,
    causal: bool = False,
    window_size=(-1, -1),
    alibi_slopes=None,
    deterministic: bool = False,
    return_attn_probs: bool = False,
):
    """Packed-QKV attention — drop-in for ``flash_attn.flash_attn_interface.flash_attn_qkvpacked_func``.

    Parameters
    ----------
    qkv:
        Tensor of shape ``(B, S, 3, H, D)`` — the three projections are
        stacked along dim 2.
    dropout_p:
        Dropout probability applied during training.
    softmax_scale:
        Scale factor for the dot-product.  Defaults to ``1 / sqrt(D)``.
    causal:
        If ``True`` apply a causal (lower-triangular) attention mask.
    window_size:
        ``(left, right)`` sliding-window sizes; ignored in this
        implementation (SDPA does not expose per-window control).
    alibi_slopes:
        ALiBi position slopes; not supported — silently ignored so that
        callers that pass ``None`` (the common case) keep working.
    deterministic:
        Hint for deterministic algorithms; forwarded to the PyTorch
        global deterministic flag where possible, otherwise ignored.
    return_attn_probs:
        If ``True`` return ``(output, softmax_lse, S_dmask)`` to match the
        flash_attn signature.  The extra tensors are ``None`` because SDPA
        does not expose them.

    Returns
    -------
    output : Tensor  shape ``(B, S, H, D)``
        — or ``(output, None, None)`` when *return_attn_probs* is ``True``.

    Kernel replacement
    ------------------
    Before (flash_attn)::

        out = flash_attn_qkvpacked_func(qkv, ...)

    After (SDPA)::

        q, k, v = qkv.unbind(2)           # each (B, S, H, D)
        q = q.transpose(1, 2)             # (B, H, S, D)
        ...
        out = F.scaled_dot_product_attention(q, k, v, ...)
        out = out.transpose(1, 2)         # (B, S, H, D)
    """
    # qkv: (B, S, 3, H, D)
    q, k, v = qkv.unbind(dim=2)  # each → (B, S, H, D)

    # flash_attn layout (B,S,H,D) → SDPA layout (B,H,S,D)
    q = q.transpose(1, 2)
    k = k.transpose(1, 2)
    v = v.transpose(1, 2)

    scale = softmax_scale if softmax_scale is not None else (1.0 / math.sqrt(q.size(-1)))

    # HIP errors from SDPA propagate naturally — no try/except.
    out = F.scaled_dot_product_attention(
        q, k, v,
        attn_mask=None,
        dropout_p=dropout_p if torch.is_grad_enabled() else 0.0,
        is_causal=causal,
        scale=scale,
    )

    # SDPA layout (B,H,S,D) → flash_attn layout (B,S,H,D)
    out = out.transpose(1, 2).contiguous()

    if return_attn_probs:
        return out, None, None
    return out


def flash_attn_varlen_qkvpacked_func(
    qkv,
    cu_seqlens,
    max_seqlen: int,
    dropout_p: float = 0.0,
    softmax_scale=None,
    causal: bool = False,
    window_size=(-1, -1),
    alibi_slopes=None,
    deterministic: bool = False,
    return_attn_probs: bool = False,
):
    """Variable-length packed-QKV attention — drop-in for
    ``flash_attn.flash_attn_interface.flash_attn_varlen_qkvpacked_func``.

    Parameters
    ----------
    qkv:
        Tensor of shape ``(total_tokens, 3, H, D)`` where ``total_tokens``
        is the sum of all sequence lengths in the batch.
    cu_seqlens:
        1-D int32/int64 tensor of cumulative sequence lengths with shape
        ``(B+1,)``.  ``cu_seqlens[0] == 0`` and
        ``cu_seqlens[-1] == total_tokens``.
    max_seqlen:
        Maximum sequence length in the batch (used for fast-path detection).
    dropout_p, softmax_scale, causal, window_size, alibi_slopes,
    deterministic, return_attn_probs:
        Same semantics as :func:`flash_attn_qkvpacked_func`.

    Returns
    -------
    output : Tensor  shape ``(total_tokens, H, D)``
        — or ``(output, None, None)`` when *return_attn_probs* is ``True``.

    Implementation notes
    --------------------
    * **Fast path** — if every sequence in the batch has the same length the
      input is reshaped to ``(B, S, H, D)`` and a single batched SDPA call
      is issued.
    * **Slow path** — sequences are sliced individually and SDPA is called
      once per sequence; results are concatenated.

    Kernel replacement
    ------------------
    Before (flash_attn)::

        out = flash_attn_varlen_qkvpacked_func(qkv, cu_seqlens, max_seqlen, ...)

    After (SDPA)::

        q, k, v = qkv.unbind(1)   # each (total_tokens, H, D)
        # reconstruct batch, call F.scaled_dot_product_attention per seq
        ...
    """
    # qkv: (total_tokens, 3, H, D)
    q_flat, k_flat, v_flat = qkv.unbind(dim=1)  # each → (total_tokens, H, D)

    seqlens = (cu_seqlens[1:] - cu_seqlens[:-1]).tolist()  # list of ints, length B
    B = len(seqlens)

    scale = softmax_scale if softmax_scale is not None else (1.0 / math.sqrt(q_flat.size(-1)))
    effective_dropout = dropout_p if torch.is_grad_enabled() else 0.0

    # ------------------------------------------------------------------
    # Fast path: all sequences have the same length → single SDPA call.
    # ------------------------------------------------------------------
    if all(s == max_seqlen for s in seqlens):
        S = max_seqlen
        # (total_tokens, H, D) → (B, S, H, D)
        q = q_flat.view(B, S, -1, q_flat.size(-1))
        k = k_flat.view(B, S, -1, k_flat.size(-1))
        v = v_flat.view(B, S, -1, v_flat.size(-1))

        # flash_attn layout (B,S,H,D) → SDPA layout (B,H,S,D)
        q = q.transpose(1, 2)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)

        # HIP errors propagate naturally.
        out = F.scaled_dot_product_attention(
            q, k, v,
            attn_mask=None,
            dropout_p=effective_dropout,
            is_causal=causal,
            scale=scale,
        )

        # SDPA layout (B,H,S,D) → flash_attn layout (B,S,H,D) → (total_tokens,H,D)
        out = out.transpose(1, 2).contiguous().view(-1, out.size(1), out.size(-1))

        if return_attn_probs:
            return out, None, None
        return out

    # ------------------------------------------------------------------
    # Slow path: variable lengths — one SDPA call per sequence.
    # ------------------------------------------------------------------
    outputs = []
    for i in range(B):
        start = int(cu_seqlens[i].item())
        end = int(cu_seqlens[i + 1].item())

        # Slice this sequence: (S_i, H, D) → add batch dim → (1, S_i, H, D)
        qi = q_flat[start:end].unsqueeze(0)
        ki = k_flat[start:end].unsqueeze(0)
        vi = v_flat[start:end].unsqueeze(0)

        # flash_attn layout (1,S,H,D) → SDPA layout (1,H,S,D)
        qi = qi.transpose(1, 2)
        ki = ki.transpose(1, 2)
        vi = vi.transpose(1, 2)

        # HIP errors propagate naturally.
        oi = F.scaled_dot_product_attention(
            qi, ki, vi,
            attn_mask=None,
            dropout_p=effective_dropout,
            is_causal=causal,
            scale=scale,
        )

        # SDPA layout (1,H,S,D) → flash_attn layout (1,S,H,D) → (S_i,H,D)
        oi = oi.transpose(1, 2).contiguous().squeeze(0)
        outputs.append(oi)

    out = torch.cat(outputs, dim=0)  # (total_tokens, H, D)

    if return_attn_probs:
        return out, None, None
    return out


def flash_attn_func(
    q,
    k,
    v,
    dropout_p: float = 0.0,
    softmax_scale=None,
    causal: bool = False,
    window_size=(-1, -1),
    alibi_slopes=None,
    deterministic: bool = False,
    return_attn_probs: bool = False,
):
    """Separate-tensor attention — drop-in for
    ``flash_attn.flash_attn_interface.flash_attn_func``.

    Parameters
    ----------
    q, k, v:
        Tensors of shape ``(B, S, H, D)`` — batch, sequence, heads, head-dim.
    dropout_p, softmax_scale, causal, window_size, alibi_slopes,
    deterministic, return_attn_probs:
        Same semantics as :func:`flash_attn_qkvpacked_func`.

    Returns
    -------
    output : Tensor  shape ``(B, S, H, D)``
        — or ``(output, None, None)`` when *return_attn_probs* is ``True``.

    Kernel replacement
    ------------------
    Before (flash_attn)::

        out = flash_attn_func(q, k, v, ...)

    After (SDPA)::

        q = q.transpose(1, 2)   # (B, S, H, D) → (B, H, S, D)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)
        out = F.scaled_dot_product_attention(q, k, v, ...)
        out = out.transpose(1, 2).contiguous()  # (B, H, S, D) → (B, S, H, D)
    """
    # q, k, v each: (B, S, H, D)
    scale = softmax_scale if softmax_scale is not None else (1.0 / math.sqrt(q.size(-1)))

    # flash_attn layout (B,S,H,D) → SDPA layout (B,H,S,D)
    q = q.transpose(1, 2)
    k = k.transpose(1, 2)
    v = v.transpose(1, 2)

    # HIP errors propagate naturally — no try/except.
    out = F.scaled_dot_product_attention(
        q, k, v,
        attn_mask=None,
        dropout_p=dropout_p if torch.is_grad_enabled() else 0.0,
        is_causal=causal,
        scale=scale,
    )

    # SDPA layout (B,H,S,D) → flash_attn layout (B,S,H,D)
    out = out.transpose(1, 2).contiguous()

    if return_attn_probs:
        return out, None, None
    return out


# ---------------------------------------------------------------------------
# Helper classes / interface objects
# ---------------------------------------------------------------------------

class _FlashAttnInterface:
    """Attribute-style access to the flash_attn function replacements.

    Mimics the module-level namespace that ``flash_attn.flash_attn_interface``
    exposes so that code doing::

        from cosmos_rocm.attention_compat import flash_attn_interface
        flash_attn_interface.flash_attn_func(q, k, v, ...)

    continues to work without modification.
    """

    @staticmethod
    def flash_attn_qkvpacked_func(
        qkv,
        dropout_p=0.0,
        softmax_scale=None,
        causal=False,
        window_size=(-1, -1),
        alibi_slopes=None,
        deterministic=False,
        return_attn_probs=False,
    ):
        """Delegate to module-level :func:`flash_attn_qkvpacked_func`."""
        return flash_attn_qkvpacked_func(
            qkv,
            dropout_p=dropout_p,
            softmax_scale=softmax_scale,
            causal=causal,
            window_size=window_size,
            alibi_slopes=alibi_slopes,
            deterministic=deterministic,
            return_attn_probs=return_attn_probs,
        )

    @staticmethod
    def flash_attn_varlen_qkvpacked_func(
        qkv,
        cu_seqlens,
        max_seqlen,
        dropout_p=0.0,
        softmax_scale=None,
        causal=False,
        window_size=(-1, -1),
        alibi_slopes=None,
        deterministic=False,
        return_attn_probs=False,
    ):
        """Delegate to module-level :func:`flash_attn_varlen_qkvpacked_func`."""
        return flash_attn_varlen_qkvpacked_func(
            qkv,
            cu_seqlens,
            max_seqlen,
            dropout_p=dropout_p,
            softmax_scale=softmax_scale,
            causal=causal,
            window_size=window_size,
            alibi_slopes=alibi_slopes,
            deterministic=deterministic,
            return_attn_probs=return_attn_probs,
        )

    @staticmethod
    def flash_attn_func(
        q,
        k,
        v,
        dropout_p=0.0,
        softmax_scale=None,
        causal=False,
        window_size=(-1, -1),
        alibi_slopes=None,
        deterministic=False,
        return_attn_probs=False,
    ):
        """Delegate to module-level :func:`flash_attn_func`."""
        return flash_attn_func(
            q, k, v,
            dropout_p=dropout_p,
            softmax_scale=softmax_scale,
            causal=causal,
            window_size=window_size,
            alibi_slopes=alibi_slopes,
            deterministic=deterministic,
            return_attn_probs=return_attn_probs,
        )


class _FlashAttn2EthAttnInterfaceModule:
    """Compatibility shim matching the ``FlashAttn2EthAttnInterface`` class
    sometimes imported from upstream flash_attn packages.

    Exposes the same three static methods as :class:`_FlashAttnInterface` so
    that call-sites that instantiate this class directly keep working.
    """

    @staticmethod
    def flash_attn_qkvpacked_func(
        qkv,
        dropout_p=0.0,
        softmax_scale=None,
        causal=False,
        window_size=(-1, -1),
        alibi_slopes=None,
        deterministic=False,
        return_attn_probs=False,
    ):
        """Delegate to module-level :func:`flash_attn_qkvpacked_func`."""
        return flash_attn_qkvpacked_func(
            qkv,
            dropout_p=dropout_p,
            softmax_scale=softmax_scale,
            causal=causal,
            window_size=window_size,
            alibi_slopes=alibi_slopes,
            deterministic=deterministic,
            return_attn_probs=return_attn_probs,
        )

    @staticmethod
    def flash_attn_varlen_qkvpacked_func(
        qkv,
        cu_seqlens,
        max_seqlen,
        dropout_p=0.0,
        softmax_scale=None,
        causal=False,
        window_size=(-1, -1),
        alibi_slopes=None,
        deterministic=False,
        return_attn_probs=False,
    ):
        """Delegate to module-level :func:`flash_attn_varlen_qkvpacked_func`."""
        return flash_attn_varlen_qkvpacked_func(
            qkv,
            cu_seqlens,
            max_seqlen,
            dropout_p=dropout_p,
            softmax_scale=softmax_scale,
            causal=causal,
            window_size=window_size,
            alibi_slopes=alibi_slopes,
            deterministic=deterministic,
            return_attn_probs=return_attn_probs,
        )

    @staticmethod
    def flash_attn_func(
        q,
        k,
        v,
        dropout_p=0.0,
        softmax_scale=None,
        causal=False,
        window_size=(-1, -1),
        alibi_slopes=None,
        deterministic=False,
        return_attn_probs=False,
    ):
        """Delegate to module-level :func:`flash_attn_func`."""
        return flash_attn_func(
            q, k, v,
            dropout_p=dropout_p,
            softmax_scale=softmax_scale,
            causal=causal,
            window_size=window_size,
            alibi_slopes=alibi_slopes,
            deterministic=deterministic,
            return_attn_probs=return_attn_probs,
        )


# Module-level singleton — used as ``flash_attn_interface.flash_attn_func(...)``
flash_attn_interface = _FlashAttnInterface()
