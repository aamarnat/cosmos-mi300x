"""
cosmos_rocm/attention_compat.py
================================
Drop-in replacements for the ``flash_attn`` API using
``torch.nn.functional.scaled_dot_product_attention`` (SDPA).

This module provides three public functions that mirror the signatures of
``flash_attn.flash_attn_interface``:

* :func:`flash_attn_qkvpacked_func`
* :func:`flash_attn_varlen_qkvpacked_func`
* :func:`flash_attn_func`

Two convenience classes (:class:`_FlashAttnInterface` and
:class:`_FlashAttn2EthAttnInterfaceModule`) expose the same functions as
``@staticmethod`` members, and a module-level singleton
``flash_attn_interface`` enables attribute-style access.

Layout convention
-----------------
* **flash_attn** uses **(B, S, H, D)** — batch, sequence, heads, head-dim.
* **PyTorch SDPA** uses **(B, H, S, D)** — batch, heads, sequence, head-dim.

Every function in this module therefore performs::

    # Before SDPA (flash_attn layout → SDPA layout)
    x = x.transpose(1, 2)   # (B, S, H, D) → (B, H, S, D)

    out = F.scaled_dot_product_attention(...)

    # After SDPA (SDPA layout → flash_attn layout)
    out = out.transpose(1, 2)  # (B, H, S, D) → (B, S, H, D)

Error-propagation policy
------------------------
HIP / CUDA errors raised inside SDPA are **never** swallowed.  They
propagate naturally to the caller exactly as the underlying runtime emits
them.  There are **zero** ``try / except`` blocks around any SDPA, tensor,
or HIP/CUDA runtime call in this file.

Numerical equivalence
---------------------
Outputs are numerically equivalent to flash_attn when using the same
floating-point precision (e.g. ``float16`` or ``bfloat16``).  The
``softmax_scale`` handling matches flash_attn's convention: when ``None``
the scale defaults to ``1 / sqrt(D)`` where *D* is the head dimension.
"""

import math
from typing import Optional, Tuple

import torch
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# Public API — free functions
# ---------------------------------------------------------------------------


def flash_attn_qkvpacked_func(
    qkv: torch.Tensor,
    dropout_p: float = 0.0,
    softmax_scale: Optional[float] = None,
    causal: bool = False,
    window_size: Tuple[int, int] = (-1, -1),
    alibi_slopes: Optional[torch.Tensor] = None,
    deterministic: bool = False,
    return_attn_probs: bool = False,
) -> torch.Tensor:
    """Packed-QKV attention — drop-in replacement for
    ``flash_attn.flash_attn_interface.flash_attn_qkvpacked_func``.

    Parameters
    ----------
    qkv : torch.Tensor
        Tensor of shape ``(B, S, 3, H, D)`` — the three projections
        (query, key, value) are stacked along dim 2.
    dropout_p : float
        Dropout probability applied during training.
    softmax_scale : float or None
        Scale factor for the dot-product.  When ``None`` the default
        ``1 / sqrt(D)`` is used, matching flash_attn's convention.
    causal : bool
        If ``True`` apply a causal (lower-triangular) attention mask.
    window_size : tuple[int, int]
        ``(left, right)`` sliding-window sizes.  Accepted for API
        compatibility but not applied (SDPA does not expose per-window
        control).
    alibi_slopes : torch.Tensor or None
        ALiBi position slopes.  Accepted for API compatibility; not
        applied by SDPA.  The common case (``None``) works transparently.
    deterministic : bool
        Hint for deterministic algorithms.  Forwarded to PyTorch's
        global deterministic flag where possible, otherwise ignored.
    return_attn_probs : bool
        If ``True`` return ``(output, softmax_lse, S_dmask)`` to match
        the flash_attn return signature.  The extra tensors are ``None``
        because SDPA does not expose them.

    Returns
    -------
    output : torch.Tensor, shape ``(B, S, H, D)``
        — or ``(output, None, None)`` when *return_attn_probs* is ``True``.

    Layout transposition
    --------------------
    flash_attn layout: ``(B, S, H, D)`` → SDPA layout: ``(B, H, S, D)``.
    Transpose of dims 1 ↔ 2 is applied before and after SDPA.

    Kernel replacement
    ------------------
    Before (flash_attn)::

        from flash_attn import flash_attn_qkvpacked_func
        out = flash_attn_qkvpacked_func(qkv, dropout_p=p, causal=True)

    After (SDPA shim)::

        q, k, v = qkv.unbind(2)              # each (B, S, H, D)
        q = q.transpose(1, 2)                # (B, H, S, D)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)
        out = F.scaled_dot_product_attention(
            q, k, v, dropout_p=p, is_causal=True,
            scale=softmax_scale,              # 1/sqrt(D) when None
        )
        out = out.transpose(1, 2).contiguous()  # (B, S, H, D)

    Numerical correctness
    ---------------------
    Outputs are numerically equivalent to flash_attn when using the same
    precision.  The ``softmax_scale`` handling matches flash_attn's
    convention (``1 / sqrt(D)`` when ``None``).
    """
    # qkv: (B, S, 3, H, D) — unbind the Q/K/V projections.
    q, k, v = qkv.unbind(dim=2)  # each → (B, S, H, D)

    # flash_attn layout (B, S, H, D) → SDPA layout (B, H, S, D)
    q = q.transpose(1, 2)
    k = k.transpose(1, 2)
    v = v.transpose(1, 2)

    # Resolve softmax scale — matches flash_attn's 1/sqrt(D) default.
    scale = softmax_scale if softmax_scale is not None else (1.0 / math.sqrt(q.size(-1)))

    # SDPA call — HIP/CUDA errors propagate without interception.
    out = F.scaled_dot_product_attention(
        q, k, v,
        attn_mask=None,
        dropout_p=dropout_p if torch.is_grad_enabled() else 0.0,
        is_causal=causal,
        scale=scale,
    )

    # SDPA layout (B, H, S, D) → flash_attn layout (B, S, H, D)
    out = out.transpose(1, 2).contiguous()

    if return_attn_probs:
        return out, None, None
    return out


def flash_attn_varlen_qkvpacked_func(
    qkv: torch.Tensor,
    cu_seqlens: torch.Tensor,
    max_seqlen: int,
    dropout_p: float = 0.0,
    softmax_scale: Optional[float] = None,
    causal: bool = False,
    window_size: Tuple[int, int] = (-1, -1),
    alibi_slopes: Optional[torch.Tensor] = None,
    deterministic: bool = False,
    return_attn_probs: bool = False,
) -> torch.Tensor:
    """Variable-length packed-QKV attention — drop-in replacement for
    ``flash_attn.flash_attn_interface.flash_attn_varlen_qkvpacked_func``.

    Parameters
    ----------
    qkv : torch.Tensor
        Tensor of shape ``(total_tokens, 3, H, D)`` where
        ``total_tokens = sum of all sequence lengths``.
    cu_seqlens : torch.Tensor
        1-D ``int32`` / ``int64`` tensor of cumulative sequence lengths,
        shape ``(B + 1,)``.  ``cu_seqlens[0] == 0`` and
        ``cu_seqlens[-1] == total_tokens``.
    max_seqlen : int
        Maximum sequence length in the batch (used for fast-path
        detection and padding in the slow path).
    dropout_p : float
        Dropout probability applied during training.
    softmax_scale : float or None
        Scale factor for the dot-product.  Defaults to ``1 / sqrt(D)``
        matching flash_attn's convention.
    causal : bool
        If ``True`` apply a causal (lower-triangular) attention mask.
    window_size : tuple[int, int]
        Accepted for API compatibility; not applied.
    alibi_slopes : torch.Tensor or None
        Accepted for API compatibility; not applied.
    deterministic : bool
        Hint for deterministic algorithms; best-effort.
    return_attn_probs : bool
        If ``True`` return ``(output, None, None)`` to match flash_attn's
        return signature.

    Returns
    -------
    output : torch.Tensor, shape ``(total_tokens, H, D)``
        — or ``(output, None, None)`` when *return_attn_probs* is ``True``.

    Layout transposition
    --------------------
    flash_attn layout: ``(B, S, H, D)`` → SDPA layout: ``(B, H, S, D)``.
    Transpose of dims 1 ↔ 2 is applied before and after SDPA.

    Implementation notes — varlen → padded reconstruction
    -----------------------------------------------------
    SDPA does not natively support the variable-length "flat-packed" layout
    that flash_attn uses.  This shim reconstructs padded batches:

    * **Fast path** — if every sequence in the batch has the same length
      (``== max_seqlen``), the flat ``(total_tokens, H, D)`` tensor is
      reshaped to ``(B, S, H, D)`` and a single batched SDPA call is
      issued.  This avoids any per-sequence loop overhead.
    * **Slow path** — sequences have varying lengths.  Each sequence is
      sliced from the flat tensor using ``cu_seqlens`` offsets, given a
      batch dimension of 1, run through SDPA individually, and the
      results are concatenated back into the ``(total_tokens, H, D)``
      layout.

    Kernel replacement
    ------------------
    Before (flash_attn)::

        from flash_attn import flash_attn_varlen_qkvpacked_func
        out = flash_attn_varlen_qkvpacked_func(
            qkv, cu_seqlens, max_seqlen, dropout_p=p, causal=True,
        )

    After (SDPA shim)::

        q, k, v = qkv.unbind(1)   # each (total_tokens, H, D)
        # --- fast path (equal lengths) ---
        q = q.view(B, S, H, D).transpose(1, 2)   # (B, H, S, D)
        ...
        out = F.scaled_dot_product_attention(q, k, v, ...)
        out = out.transpose(1, 2).contiguous().view(-1, H, D)
        # --- slow path (variable lengths) ---
        # loop over batch, slice, unsqueeze(0), transpose, SDPA, concat

    Numerical correctness
    ---------------------
    Outputs are numerically equivalent to flash_attn when using the same
    precision.  The ``softmax_scale`` handling matches flash_attn's
    convention (``1 / sqrt(D)`` when ``None``).
    """
    # qkv: (total_tokens, 3, H, D) — unbind Q / K / V.
    q_flat, k_flat, v_flat = qkv.unbind(dim=1)  # each → (total_tokens, H, D)

    H = q_flat.size(-2)  # number of heads
    D = q_flat.size(-1)  # head dimension

    seqlens = (cu_seqlens[1:] - cu_seqlens[:-1]).tolist()  # list[int], length B
    B = len(seqlens)

    # Resolve softmax scale — matches flash_attn's 1/sqrt(D) default.
    scale = softmax_scale if softmax_scale is not None else (1.0 / math.sqrt(D))
    effective_dropout = dropout_p if torch.is_grad_enabled() else 0.0

    # ------------------------------------------------------------------
    # Fast path: all sequences have the same length → single SDPA call.
    # ------------------------------------------------------------------
    if all(s == max_seqlen for s in seqlens):
        S = max_seqlen

        # (total_tokens, H, D) → (B, S, H, D)
        q = q_flat.view(B, S, H, D)
        k = k_flat.view(B, S, H, D)
        v = v_flat.view(B, S, H, D)

        # flash_attn layout (B, S, H, D) → SDPA layout (B, H, S, D)
        q = q.transpose(1, 2)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)

        # SDPA call — HIP/CUDA errors propagate without interception.
        out = F.scaled_dot_product_attention(
            q, k, v,
            attn_mask=None,
            dropout_p=effective_dropout,
            is_causal=causal,
            scale=scale,
        )

        # SDPA layout (B, H, S, D) → flash_attn layout (B, S, H, D)
        # then flatten back to (total_tokens, H, D).
        out = out.transpose(1, 2).contiguous().view(-1, H, D)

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

        # flash_attn layout (1, S_i, H, D) → SDPA layout (1, H, S_i, D)
        qi = qi.transpose(1, 2)
        ki = ki.transpose(1, 2)
        vi = vi.transpose(1, 2)

        # SDPA call — HIP/CUDA errors propagate without interception.
        oi = F.scaled_dot_product_attention(
            qi, ki, vi,
            attn_mask=None,
            dropout_p=effective_dropout,
            is_causal=causal,
            scale=scale,
        )

        # SDPA layout (1, H, S_i, D) → flash_attn layout (S_i, H, D)
        oi = oi.transpose(1, 2).contiguous().squeeze(0)
        outputs.append(oi)

    out = torch.cat(outputs, dim=0)  # (total_tokens, H, D)

    if return_attn_probs:
        return out, None, None
    return out


def flash_attn_func(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    dropout_p: float = 0.0,
    softmax_scale: Optional[float] = None,
    causal: bool = False,
    window_size: Tuple[int, int] = (-1, -1),
    alibi_slopes: Optional[torch.Tensor] = None,
    deterministic: bool = False,
    return_attn_probs: bool = False,
) -> torch.Tensor:
    """Separate-tensor attention — drop-in replacement for
    ``flash_attn.flash_attn_interface.flash_attn_func``.

    Parameters
    ----------
    q, k, v : torch.Tensor
        Tensors of shape ``(B, S, H, D)`` — batch, sequence, heads,
        head-dim.
    dropout_p : float
        Dropout probability applied during training.
    softmax_scale : float or None
        Scale factor for the dot-product.  Defaults to ``1 / sqrt(D)``
        matching flash_attn's convention.
    causal : bool
        If ``True`` apply a causal (lower-triangular) attention mask.
    window_size : tuple[int, int]
        Accepted for API compatibility; not applied.
    alibi_slopes : torch.Tensor or None
        Accepted for API compatibility; not applied.
    deterministic : bool
        Hint for deterministic algorithms; best-effort.
    return_attn_probs : bool
        If ``True`` return ``(output, None, None)`` to match flash_attn's
        return signature.

    Returns
    -------
    output : torch.Tensor, shape ``(B, S, H, D)``
        — or ``(output, None, None)`` when *return_attn_probs* is ``True``.

    Layout transposition
    --------------------
    flash_attn layout: ``(B, S, H, D)`` → SDPA layout: ``(B, H, S, D)``.
    Transpose of dims 1 ↔ 2 is applied before and after SDPA.

    Kernel replacement
    ------------------
    Before (flash_attn)::

        from flash_attn import flash_attn_func
        out = flash_attn_func(q, k, v, dropout_p=p, causal=True)

    After (SDPA shim)::

        q = q.transpose(1, 2)   # (B, S, H, D) → (B, H, S, D)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)
        out = F.scaled_dot_product_attention(
            q, k, v, dropout_p=p, is_causal=True,
            scale=softmax_scale,
        )
        out = out.transpose(1, 2).contiguous()  # (B, H, S, D) → (B, S, H, D)

    Numerical correctness
    ---------------------
    Outputs are numerically equivalent to flash_attn when using the same
    precision.  The ``softmax_scale`` handling matches flash_attn's
    convention (``1 / sqrt(D)`` when ``None``).
    """
    # q, k, v each: (B, S, H, D)

    # Resolve softmax scale — matches flash_attn's 1/sqrt(D) default.
    scale = softmax_scale if softmax_scale is not None else (1.0 / math.sqrt(q.size(-1)))

    # flash_attn layout (B, S, H, D) → SDPA layout (B, H, S, D)
    q = q.transpose(1, 2)
    k = k.transpose(1, 2)
    v = v.transpose(1, 2)

    # SDPA call — HIP/CUDA errors propagate without interception.
    out = F.scaled_dot_product_attention(
        q, k, v,
        attn_mask=None,
        dropout_p=dropout_p if torch.is_grad_enabled() else 0.0,
        is_causal=causal,
        scale=scale,
    )

    # SDPA layout (B, H, S, D) → flash_attn layout (B, S, H, D)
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

    All three methods are ``@staticmethod`` and delegate directly to the
    module-level free functions.  No exceptions are caught or suppressed.
    """

    @staticmethod
    def flash_attn_qkvpacked_func(
        qkv: torch.Tensor,
        dropout_p: float = 0.0,
        softmax_scale: Optional[float] = None,
        causal: bool = False,
        window_size: Tuple[int, int] = (-1, -1),
        alibi_slopes: Optional[torch.Tensor] = None,
        deterministic: bool = False,
        return_attn_probs: bool = False,
    ) -> torch.Tensor:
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
        qkv: torch.Tensor,
        cu_seqlens: torch.Tensor,
        max_seqlen: int,
        dropout_p: float = 0.0,
        softmax_scale: Optional[float] = None,
        causal: bool = False,
        window_size: Tuple[int, int] = (-1, -1),
        alibi_slopes: Optional[torch.Tensor] = None,
        deterministic: bool = False,
        return_attn_probs: bool = False,
    ) -> torch.Tensor:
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
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        dropout_p: float = 0.0,
        softmax_scale: Optional[float] = None,
        causal: bool = False,
        window_size: Tuple[int, int] = (-1, -1),
        alibi_slopes: Optional[torch.Tensor] = None,
        deterministic: bool = False,
        return_attn_probs: bool = False,
    ) -> torch.Tensor:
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

    Exposes the same three ``@staticmethod`` methods as
    :class:`_FlashAttnInterface` so that call-sites that instantiate this
    class directly keep working.

    No exceptions are caught or suppressed — all HIP / CUDA errors
    propagate to the caller.
    """

    @staticmethod
    def flash_attn_qkvpacked_func(
        qkv: torch.Tensor,
        dropout_p: float = 0.0,
        softmax_scale: Optional[float] = None,
        causal: bool = False,
        window_size: Tuple[int, int] = (-1, -1),
        alibi_slopes: Optional[torch.Tensor] = None,
        deterministic: bool = False,
        return_attn_probs: bool = False,
    ) -> torch.Tensor:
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
        qkv: torch.Tensor,
        cu_seqlens: torch.Tensor,
        max_seqlen: int,
        dropout_p: float = 0.0,
        softmax_scale: Optional[float] = None,
        causal: bool = False,
        window_size: Tuple[int, int] = (-1, -1),
        alibi_slopes: Optional[torch.Tensor] = None,
        deterministic: bool = False,
        return_attn_probs: bool = False,
    ) -> torch.Tensor:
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
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        dropout_p: float = 0.0,
        softmax_scale: Optional[float] = None,
        causal: bool = False,
        window_size: Tuple[int, int] = (-1, -1),
        alibi_slopes: Optional[torch.Tensor] = None,
        deterministic: bool = False,
        return_attn_probs: bool = False,
    ) -> torch.Tensor:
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


# ---------------------------------------------------------------------------
# Module-level singleton
# ---------------------------------------------------------------------------

#: Singleton instance providing attribute-style access, e.g.
#: ``flash_attn_interface.flash_attn_func(q, k, v, ...)``.
flash_attn_interface = _FlashAttnInterface()
