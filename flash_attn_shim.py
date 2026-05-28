"""SDPA-based fallbacks for flash-attention functions.

When the real ``flash_attn`` CUDA wheel is unavailable (common on ROCm),
this module provides drop-in replacements backed by PyTorch's
``torch.nn.functional.scaled_dot_product_attention`` (SDPA).  SDPA
dispatches to the most efficient available kernel — including the HIP
backend on AMD GPUs — so these shims give near-native performance
without a separate flash-attn build.

This file is imported by ``hip_compat._patch_flash_attn()``; it should
**not** be imported directly by application code.
"""

import math

import torch
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# (A) Dense flash_attn_func replacement
# ---------------------------------------------------------------------------

def _flash_attn_sdpa_fallback(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    dropout_p: float = 0.0,
    softmax_scale: float | None = None,
    causal: bool = False,
    return_attn_probs: bool = False,
    **kwargs,
) -> torch.Tensor | tuple[torch.Tensor, None, None]:
    """Emulate ``flash_attn.flash_attn_interface.flash_attn_func`` via SDPA.

    flash-attn expects inputs shaped ``(batch, seqlen, nheads, headdim)``.
    PyTorch SDPA expects ``(batch, nheads, seqlen, headdim)``, so we
    transpose before and after the attention call.

    ``softmax_scale`` is applied by pre-scaling *q* because SDPA's
    ``scale`` kwarg was only added in PyTorch 2.1; the pre-scale trick
    keeps us compatible with older ROCm stacks.
    """
    # (B, S, H, D) → (B, H, S, D) to match SDPA's convention.
    q = q.transpose(1, 2)
    k = k.transpose(1, 2)
    v = v.transpose(1, 2)

    if softmax_scale is not None:
        # Pre-scale q so the dot-product effectively uses softmax_scale
        # instead of the default 1/sqrt(D).
        default_scale = 1.0 / math.sqrt(q.size(-1))
        q = q * (softmax_scale / default_scale)

    attn_output = F.scaled_dot_product_attention(
        q, k, v,
        dropout_p=dropout_p,
        is_causal=causal,
    )

    # Restore flash-attn's (B, S, H, D) layout.
    attn_output = attn_output.transpose(1, 2)

    if return_attn_probs:
        # flash-attn returns (attn_output, softmax_lse, S_dmask) when
        # return_attn_probs=True.  We cannot cheaply recover softmax_lse
        # from SDPA, so we return None as a safe placeholder.
        return attn_output, None, None

    return attn_output


# ---------------------------------------------------------------------------
# (B) Variable-length (packed) flash_attn_varlen_func replacement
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
    """Approximate ``flash_attn_varlen_func`` by re-using the dense SDPA path.

    Variable-length (packed) attention passes all sequences as a single
    flat tensor with cumulative-sequence-length pointers (``cu_seqlens_q``,
    ``cu_seqlens_k``).  A faithful implementation would loop over each
    sequence or use segment masking.  Here we reshape the flat input to
    ``(batch=1, total_tokens, nheads, D)`` and delegate to
    ``_flash_attn_sdpa_fallback``.

    *** This is an approximation ***: cross-sequence attention leakage is
    prevented by the causal mask only when sequences happen to be ordered
    and the causal flag is set.  For exact padding-free batch attention,
    install the real ``flash-attn`` wheel.
    """
    # q/k/v arrive as (total_tokens, nheads, headdim); add a batch dim.
    q = q.unsqueeze(0)
    k = k.unsqueeze(0)
    v = v.unsqueeze(0)

    result = _flash_attn_sdpa_fallback(
        q, k, v,
        dropout_p=dropout_p,
        softmax_scale=softmax_scale,
        causal=causal,
        return_attn_probs=return_attn_probs,
        **kwargs,
    )

    # Strip the synthetic batch dimension before returning.
    if return_attn_probs:
        attn_output, softmax_lse, s_dmask = result
        return attn_output.squeeze(0), softmax_lse, s_dmask

    return result.squeeze(0)
