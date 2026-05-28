"""SDPA-based fallbacks for flash-attention functions.

When the real ``flash_attn`` CUDA wheel is unavailable (common on ROCm/HIP),
this module provides drop-in replacements backed by PyTorch's
``torch.nn.functional.scaled_dot_product_attention`` (SDPA).  SDPA
dispatches to the most efficient available kernel — including the HIP
backend on AMD GPUs — so these shims give near-native performance
without a separate flash-attn build.

**Why this fallback exists:** The ``flash_attn`` package ships only
pre-compiled CUDA kernels.  ROCm environments cannot use that wheel, but
PyTorch's SDPA already has a HIP-optimised path.  These shims bridge the
API gap so that downstream code written for ``flash_attn`` works unchanged.

This file is imported by ``hip_compat._patch_flash_attn()``; it should
**not** be imported directly by application code.
"""

import math
import warnings

import torch
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# (A) Dense flash_attn_func replacement (~50 lines including docstring)
# ---------------------------------------------------------------------------

def _flash_attn_sdpa_fallback(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    dropout_p: float = 0.0,
    softmax_scale: float | None = None,
    causal: bool = False,
    return_attn_probs: bool = False,
    *,
    attn_mask: torch.Tensor | None = None,
    **kwargs,
) -> torch.Tensor | tuple[torch.Tensor, None, None]:
    """Emulate ``flash_attn.flash_attn_interface.flash_attn_func`` via SDPA.

    flash-attn expects inputs shaped ``(batch, seqlen, nheads, headdim)``.
    PyTorch SDPA expects ``(batch, nheads, seqlen, headdim)``, so we
    transpose before and after the attention call.

    ``softmax_scale`` is applied by pre-scaling *q* because SDPA's
    ``scale`` kwarg was only added in PyTorch 2.1; the pre-scale trick
    keeps us compatible with older ROCm PyTorch builds.
    """
    # (B, S, H, D) → (B, H, S, D) to match SDPA's convention.
    q = q.transpose(1, 2)
    k = k.transpose(1, 2)
    v = v.transpose(1, 2)

    # Apply softmax_scale by adjusting q.  SDPA internally uses
    # 1/sqrt(D); we compensate so the effective scale is softmax_scale.
    if softmax_scale is not None:
        default_scale = 1.0 / math.sqrt(q.size(-1))
        q = q * (softmax_scale / default_scale)

    # When an explicit attn_mask is provided (e.g. from the varlen path),
    # we must NOT also set is_causal=True — PyTorch raises if both are given.
    attn_output = F.scaled_dot_product_attention(
        q, k, v,
        attn_mask=attn_mask,
        dropout_p=dropout_p,
        is_causal=(causal and attn_mask is None),
    )

    # Restore flash-attn's (B, S, H, D) layout.
    attn_output = attn_output.transpose(1, 2)

    if return_attn_probs:
        # flash-attn returns (attn_output, softmax_lse, S_dmask) when
        # return_attn_probs=True.  SDPA does not expose attention weights
        # or log-sum-exp values, so we return None placeholders.
        # Warn loudly so callers that actually inspect these values are
        # alerted rather than silently getting wrong results.
        warnings.warn(
            "[flash_attn_shim] return_attn_probs=True requested but SDPA "
            "fallback cannot provide attention probabilities or softmax_lse. "
            "Returning (output, None, None).  Install the real flash_attn "
            "package if you need these values.",
            stacklevel=2,
        )
        return attn_output, None, None

    return attn_output


# ---------------------------------------------------------------------------
# (B) Variable-length (packed) flash_attn_varlen_func replacement (~45 lines)
# ---------------------------------------------------------------------------

def _flash_attn_varlen_fallback(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    cu_seqlens_k: torch.Tensor,
    max_seqlen_q: int,
    max_seqlen_k: int,
    dropout_p: float = 0.0,
    softmax_scale: float | None = None,
    causal: bool = False,
    return_attn_probs: bool = False,
    **kwargs,
) -> torch.Tensor | tuple[torch.Tensor, None, None]:
    """Approximate ``flash_attn_varlen_func`` by padding + masking via SDPA.

    Variable-length (packed) attention passes all sequences concatenated
    into a single flat tensor with cumulative-sequence-length pointers
    (``cu_seqlens_q``, ``cu_seqlens_k``).

    **Reshape logic:** We pad each sequence to ``max_seqlen_*`` and stack
    into a (B, max_seqlen, H, D) tensor.  An attention mask is built from
    the cu_seqlens to prevent cross-sequence leakage, even when
    ``causal=False``.

    **Limitation:** This is a padding-based approximation.  It uses extra
    memory proportional to total padding and is not as efficient as the
    real flash-attn varlen kernel.  Install the real ``flash_attn`` wheel
    for production workloads.
    """
    # q/k/v arrive as (total_tokens, nheads, headdim).
    nheads = q.size(1)
    headdim = q.size(2)
    batch_size = cu_seqlens_q.size(0) - 1

    # --- Pad and stack into (B, max_seqlen, H, D) ---
    # Each sequence i spans [cu_seqlens[i], cu_seqlens[i+1]) in the flat
    # tensor.  We zero-pad to max_seqlen so SDPA can operate in batch.
    def _pad_and_stack(flat: torch.Tensor, cu_seqlens: torch.Tensor,
                       max_seqlen: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Return (padded tensor, boolean valid-token mask of shape (B, S))."""
        B = cu_seqlens.size(0) - 1
        H, D = flat.size(1), flat.size(2)
        padded = flat.new_zeros(B, max_seqlen, H, D)
        mask = torch.zeros(B, max_seqlen, dtype=torch.bool,
                           device=flat.device)
        for i in range(B):
            start = cu_seqlens[i].item()
            end = cu_seqlens[i + 1].item()
            length = end - start
            padded[i, :length] = flat[start:end]
            mask[i, :length] = True
        return padded, mask

    q_padded, q_mask = _pad_and_stack(q, cu_seqlens_q, max_seqlen_q)
    k_padded, k_mask = _pad_and_stack(k, cu_seqlens_k, max_seqlen_k)
    v_padded, _      = _pad_and_stack(v, cu_seqlens_k, max_seqlen_k)

    # --- Build attention mask to prevent cross-sequence leakage ---
    # mask shape: (B, 1, S_q, S_k) — broadcastable over heads.
    # A position is valid iff BOTH the query and key positions are real
    # (non-padding) tokens in the same sequence.
    attn_mask = q_mask.unsqueeze(2) & k_mask.unsqueeze(1)  # (B, S_q, S_k)

    if causal:
        # Combine with a causal (lower-triangular) mask.
        causal_mask = torch.ones(
            max_seqlen_q, max_seqlen_k,
            dtype=torch.bool, device=q.device,
        ).tril()
        attn_mask = attn_mask & causal_mask.unsqueeze(0)

    # SDPA wants float -inf for masked positions, not a bool mask,
    # when we need to combine causal + padding masks.
    float_mask = torch.zeros_like(attn_mask, dtype=q.dtype)
    float_mask.masked_fill_(~attn_mask, float("-inf"))
    float_mask = float_mask.unsqueeze(1)  # (B, 1, S_q, S_k) for head broadcast

    result = _flash_attn_sdpa_fallback(
        q_padded, k_padded, v_padded,
        dropout_p=dropout_p,
        softmax_scale=softmax_scale,
        causal=False,  # causal already baked into float_mask
        return_attn_probs=return_attn_probs,
        attn_mask=float_mask,
    )

    # --- Extract valid tokens back to flat (total_q, H, D) ---
    def _unpad(padded: torch.Tensor, cu_seqlens: torch.Tensor) -> torch.Tensor:
        """Remove padding and concatenate back to (total_tokens, H, D)."""
        chunks = []
        for i in range(cu_seqlens.size(0) - 1):
            length = cu_seqlens[i + 1].item() - cu_seqlens[i].item()
            chunks.append(padded[i, :length])
        return torch.cat(chunks, dim=0)

    if return_attn_probs:
        attn_output, softmax_lse, s_dmask = result
        return _unpad(attn_output, cu_seqlens_q), softmax_lse, s_dmask

    return _unpad(result, cu_seqlens_q)
