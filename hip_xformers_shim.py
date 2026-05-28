"""SDPA-based fallbacks for xformers attention functions.

When the real ``xformers`` CUDA wheel is unavailable (common on ROCm/HIP),
this module provides drop-in replacements backed by PyTorch's
``torch.nn.functional.scaled_dot_product_attention`` (SDPA).  SDPA
dispatches to the most efficient available kernel — including the HIP
backend on AMD GPUs — so these shims give near-native performance
without a separate xformers build.

**Why this fallback exists:** The ``xformers`` package ships pre-compiled
CUDA kernels.  ROCm environments cannot use that wheel, but PyTorch's
SDPA already has a HIP-optimised path.  These shims bridge the API gap so
that downstream code written for ``xformers.ops`` works unchanged.

This file is imported by ``hip_compat._patch_xformers()``; it should
**not** be imported directly by application code.
"""

import math

import torch
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# LowerTriangularMask stub
# ---------------------------------------------------------------------------

class LowerTriangularMask:
    """Sentinel type representing a causal lower-triangular attention mask.

    Mirrors ``xformers.ops.LowerTriangularMask`` so that code doing
    ``isinstance(attn_bias, LowerTriangularMask)`` continues to work when
    the real xformers package is absent.
    """


# ---------------------------------------------------------------------------
# memory_efficient_attention fallback
# ---------------------------------------------------------------------------

def memory_efficient_attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    attn_bias=None,
    p: float = 0.0,
    scale: float | None = None,
) -> torch.Tensor:
    """Emulate ``xformers.ops.memory_efficient_attention`` via SDPA.

    xformers expects inputs shaped ``(B, S, H, D)``.  SDPA expects
    ``(B, H, S, D)``, so we transpose around the call.

    ``attn_bias`` handling:

    - ``LowerTriangularMask`` → ``is_causal=True``.  xformers defines
      LowerTriangularMask as a causal (autoregressive) mask; mapping it
      to SDPA's ``is_causal`` flag lets the backend choose the most
      efficient causal kernel (e.g. Flash-Attention or the HIP efficient-
      attention path) instead of materialising an explicit mask tensor.
    - Any ``torch.Tensor`` attn_bias → converted to a float additive mask
      and passed as ``attn_mask``.  xformers treats attn_bias as an
      additive pre-softmax bias (not a boolean mask), so we cast to the
      query dtype rather than fill-with-inf.
    - ``None`` → no mask.
    """
    # (B, S, H, D) → (B, H, S, D) to match SDPA's convention.
    query = query.transpose(1, 2)
    key = key.transpose(1, 2)
    value = value.transpose(1, 2)

    # Apply caller-supplied scale by adjusting query.  SDPA's ``scale``
    # kwarg was added in PyTorch 2.1; pre-scaling keeps us compatible
    # with older ROCm PyTorch builds.
    if scale is not None:
        default_scale = 1.0 / math.sqrt(query.size(-1))
        query = query * (scale / default_scale)

    is_causal = False
    attn_mask = None

    if isinstance(attn_bias, LowerTriangularMask):
        # LowerTriangularMask is a causal sentinel; use SDPA's fast path.
        is_causal = True
    elif isinstance(attn_bias, torch.Tensor):
        # xformers attn_bias is an additive float bias, not a bool mask.
        attn_mask = attn_bias.to(query.dtype)

    out = F.scaled_dot_product_attention(
        query, key, value,
        attn_mask=attn_mask,
        dropout_p=p,
        is_causal=is_causal,
    )

    # Restore xformers' (B, S, H, D) layout.
    return out.transpose(1, 2)
