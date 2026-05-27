"""SDPA-based fallbacks for flash_attn when the CUDA flash_attn package is
unavailable on ROCm/HIP.
"""

import sys
import types
import torch


def _ensure_sdpa_available():
    """Verify that scaled_dot_product_attention is present in this build."""
    if not hasattr(torch.nn.functional, "scaled_dot_product_attention"):
        raise RuntimeError(
            "scaled_dot_product_attention is not available in this PyTorch "
            "build (requires >=2.0). Cannot create flash_attn fallback."
        )


def flash_attn_func(q, k, v, dropout_p=0.0, softmax_scale=None, causal=False, **kwargs):
    """Fallback replacing the CUDA-only flash_attn_func with torch SDPA.

    This shim exists because flash_attn ships a native CUDA kernel that is
    unavailable on ROCm/HIP.  It accepts Q, K, V in (batch, seqlen, nheads,
    headdim) layout, transposes to (batch, nheads, seqlen, headdim) for SDPA,
    and transposes the result back.

    Numerically equivalent to SDPA on CPU reference.
    """
    _ensure_sdpa_available()

    # (batch, seqlen, nheads, headdim) -> (batch, nheads, seqlen, headdim)
    q = q.transpose(1, 2)
    k = k.transpose(1, 2)
    v = v.transpose(1, 2)

    scale = softmax_scale if softmax_scale is not None else q.shape[-1] ** -0.5

    out = torch.nn.functional.scaled_dot_product_attention(
        q, k, v,
        attn_mask=None,
        dropout_p=dropout_p,
        is_causal=causal,
        scale=scale,
    )

    # (batch, nheads, seqlen, headdim) -> (batch, seqlen, nheads, headdim)
    return out.transpose(1, 2).contiguous()


def flash_attn_varlen_func(
    q, k, v,
    cu_seqlens_q, cu_seqlens_k,
    max_seqlen_q, max_seqlen_k,
    dropout_p=0.0, softmax_scale=None, causal=False, **kwargs,
):
    """Fallback for variable-length flash attention.

    Loops over sequences defined by cu_seqlens_q / cu_seqlens_k, applying
    torch SDPA per sequence.  Each element is extracted as a slice, reshaped
    from (seqlen_i, nheads, headdim) to (1, nheads, seqlen_i, headdim) for
    SDPA, then reshaped back and appended.

    Numerically equivalent to SDPA on CPU reference.  Not optimized for
    throughput — this is a correctness fallback.
    """
    _ensure_sdpa_available()

    nheads = q.shape[1]
    headdim = q.shape[2]
    batch_size = cu_seqlens_q.shape[0] - 1

    scale = softmax_scale if softmax_scale is not None else headdim ** -0.5

    outputs = []
    for i in range(batch_size):
        q_start = int(cu_seqlens_q[i])
        q_end = int(cu_seqlens_q[i + 1])
        k_start = int(cu_seqlens_k[i])
        k_end = int(cu_seqlens_k[i + 1])

        # (seqlen_i, nheads, headdim) -> (1, nheads, seqlen_i, headdim)
        qi = q[q_start:q_end].unsqueeze(0).transpose(1, 2)
        ki = k[k_start:k_end].unsqueeze(0).transpose(1, 2)
        vi = v[k_start:k_end].unsqueeze(0).transpose(1, 2)

        oi = torch.nn.functional.scaled_dot_product_attention(
            qi, ki, vi,
            attn_mask=None,
            dropout_p=dropout_p,
            is_causal=causal,
            scale=scale,
        )

        # (1, nheads, seqlen_i, headdim) -> (seqlen_i, nheads, headdim)
        oi = oi.transpose(1, 2).squeeze(0).contiguous()
        outputs.append(oi)

    return torch.cat(outputs, dim=0)


def patch_flash_attn():
    """Check if flash_attn is importable; if so, return empty list.

    Otherwise, build an SDPA-backed shim module and register it in
    sys.modules so that downstream ``import flash_attn`` succeeds
    transparently.

    Returns a list of patched entry-point names (empty when the real
    package is already available).
    """
    try:
        import flash_attn  # noqa: F401
        return []
    except ImportError:
        pass

    _ensure_sdpa_available()

    shim = types.ModuleType("flash_attn")
    shim.__package__ = "flash_attn"
    shim.__path__ = []
    shim.flash_attn_func = flash_attn_func
    shim.flash_attn_varlen_func = flash_attn_varlen_func

    interface = types.ModuleType("flash_attn.flash_attn_interface")
    interface.__package__ = "flash_attn"
    interface.flash_attn_func = flash_attn_func
    interface.flash_attn_varlen_func = flash_attn_varlen_func
    shim.flash_attn_interface = interface

    sys.modules["flash_attn"] = shim
    sys.modules["flash_attn.flash_attn_interface"] = interface

    return ["flash_attn.flash_attn_func", "flash_attn.flash_attn_varlen_func"]
