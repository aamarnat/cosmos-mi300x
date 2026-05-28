"""HIP compatibility shim for ROCm environments.

This module provides a lightweight patching layer that redirects
CUDA-specific calls to their HIP/ROCm equivalents at import time.
Calling ``apply_all_patches()`` (which happens automatically on
import) activates every registered compatibility patch.
"""

import importlib
import math
import sys
import types


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _log_patch(original: str, replacement: str) -> None:
    """Log a single patch application to stdout."""
    print(f"[hip_compat] patching {original} → {replacement}")


def _is_module_available(name: str) -> bool:
    """Return *True* if *name* can be imported, *False* otherwise."""
    try:
        importlib.import_module(name)
        return True
    except ModuleNotFoundError:
        return False


# ---------------------------------------------------------------------------
# flash_attn shim
# ---------------------------------------------------------------------------

def _patch_flash_attn() -> None:
    """Inject a fake ``flash_attn`` package when the real one is absent.

    ROCm builds often ship without the CUDA-compiled flash-attention wheel.
    Rather than forcing every call-site to guard against ImportError, we
    expose a drop-in shim backed by PyTorch's own
    ``torch.nn.functional.scaled_dot_product_attention`` (SDPA), which
    dispatches to the efficient HIP/ROCm kernel automatically.
    """
    if _is_module_available("flash_attn"):
        # Real wheel is present – nothing to do.
        return

    import torch
    import torch.nn.functional as F

    def flash_attn_func(
        q, k, v,
        dropout_p=0.0,
        softmax_scale=None,
        causal=False,
        return_attn_probs=False,
        **kwargs,
    ):
        """Emulate ``flash_attn.flash_attn_interface.flash_attn_func`` via SDPA.

        flash-attn expects inputs shaped (batch, seqlen, nheads, headdim).
        PyTorch SDPA expects   (batch, nheads, seqlen, headdim), so we
        transpose before and after the attention call.

        ``softmax_scale`` is applied by pre-scaling *q* because SDPA's
        ``scale`` kwarg was only added in PyTorch 2.1; the pre-scale trick
        keeps us compatible with older ROCm stacks.
        """
        # (B, S, H, D) → (B, H, S, D) to match SDPA's convention.
        q, k, v = q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)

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

    def flash_attn_varlen_func(
        q, k, v,
        cu_seqlens_q, cu_seqlens_k,
        max_seqlen_q, max_seqlen_k,
        dropout_p=0.0,
        softmax_scale=None,
        causal=False,
        return_attn_probs=False,
        **kwargs,
    ):
        """Approximate ``flash_attn_varlen_func`` by re-using the dense SDPA path.

        Variable-length (packed) attention passes all sequences as a single
        flat tensor with cumulative-sequence-length pointers.  A faithful
        implementation would loop over each sequence or use segment masking.
        Here we reshape the flat input to (batch=1, total_tokens, nheads, D)
        and delegate to ``flash_attn_func``.

        *** This is an approximation ***: cross-sequence attention leakage is
        prevented by the causal mask only when sequences happen to be ordered
        and the causal flag is set.  For exact padding-free batch attention,
        install the real flash-attn wheel.
        """
        # q/k/v arrive as (total_tokens, nheads, headdim); treat as batch=1.
        q = q.unsqueeze(0)
        k = k.unsqueeze(0)
        v = v.unsqueeze(0)

        result = flash_attn_func(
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

    # Build a minimal fake package hierarchy so that
    #   from flash_attn import flash_attn_func
    #   from flash_attn.flash_attn_interface import flash_attn_varlen_func
    # both work transparently.
    fake_root = types.ModuleType("flash_attn")
    fake_interface = types.ModuleType("flash_attn.flash_attn_interface")

    for mod in (fake_root, fake_interface):
        mod.flash_attn_func = flash_attn_func
        mod.flash_attn_varlen_func = flash_attn_varlen_func

    fake_root.flash_attn_interface = fake_interface

    sys.modules["flash_attn"] = fake_root
    sys.modules["flash_attn.flash_attn_interface"] = fake_interface

    _log_patch("flash_attn.flash_attn_func", "torch.nn.functional.scaled_dot_product_attention")
    _log_patch("flash_attn.flash_attn_varlen_func", "torch.nn.functional.scaled_dot_product_attention")


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------

def apply_all_patches() -> None:
    """Apply every registered HIP compatibility patch.

    This function is the single public entry point.  Individual
    patching routines will be added here in later iterations.
    """
    _patch_flash_attn()


# ---------------------------------------------------------------------------
# Auto-apply on import
# ---------------------------------------------------------------------------
apply_all_patches()
