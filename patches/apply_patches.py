#!/usr/bin/env python3
"""ROCm/HIP compatibility shim layer using sys.modules injection.

This module provides a complete set of stub modules for flash_attn, apex, and
xformers that are injected into sys.modules before any downstream imports occur.
All stubs delegate to PyTorch-native equivalents (F.scaled_dot_product_attention,
nn.LayerNorm) so that no upstream source files are modified.  On CUDA builds every
patch function is a safe no-op.
"""

# NOTE (team rule — hipify-clang): hipify-clang is not applicable here because we are
# shimming Python-level module imports (flash_attn, apex, xformers) via sys.modules
# injection, not converting CUDA C++ kernel source code. hipify-clang operates on
# .cu/.cuh files and cannot address Python import-time compatibility. Manual stub
# creation is the correct approach for this layer.

import sys
import types
import logging
import functools

import torch
import torch.nn as nn
import torch.nn.functional as F

logger = logging.getLogger(__name__)

IS_ROCM = hasattr(torch.version, "hip") and torch.version.hip is not None


# ---------------------------------------------------------------------------
# SECTION 2: patch_flash_attn
# ---------------------------------------------------------------------------

def patch_flash_attn() -> None:
    """Inject a stub ``flash_attn`` package backed by SDPA into sys.modules."""

    if not IS_ROCM:
        logger.info("CUDA detected, skipping patch_flash_attn stub")
        return

    # ------------------------------------------------------------------
    # Core attention helpers
    # ------------------------------------------------------------------

    def flash_attn_func(
        q,
        k,
        v,
        dropout_p: float = 0.0,
        softmax_scale=None,
        causal: bool = False,
        **kwargs,
    ):
        # WHY: Cosmos imports flash_attn directly. SDPA provides equivalent functionality on ROCm.
        # Transpose q, k, v from (B, S, H, D) -> (B, H, S, D)
        q = q.transpose(1, 2)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)

        if softmax_scale is not None:
            q = q * softmax_scale

        out = F.scaled_dot_product_attention(
            q, k, v,
            dropout_p=dropout_p,
            is_causal=causal,
        )

        # Transpose out back from (B, H, S, D) -> (B, S, H, D)
        out = out.transpose(1, 2)

        # Return (output, None) — None is LSE placeholder
        return (out, None)

    def flash_attn_varlen_func(
        q,
        k,
        v,
        cu_seqlens_q,
        cu_seqlens_k,
        max_seqlen_q: int,
        max_seqlen_k: int,
        dropout_p: float = 0.0,
        softmax_scale=None,
        causal: bool = False,
        **kwargs,
    ):
        # WHY: Variable-length flash attention fallback; unsqueeze to create batch dim for SDPA.
        q = q.unsqueeze(0).transpose(1, 2)
        k = k.unsqueeze(0).transpose(1, 2)
        v = v.unsqueeze(0).transpose(1, 2)

        if softmax_scale is not None:
            q = q * softmax_scale

        out = F.scaled_dot_product_attention(
            q, k, v,
            dropout_p=dropout_p,
            is_causal=causal,
        )

        out = out.transpose(1, 2).squeeze(0)

        return (out, None)

    # ------------------------------------------------------------------
    # FlashSelfAttention nn.Module
    # ------------------------------------------------------------------

    class FlashSelfAttention(nn.Module):
        """Minimal FlashSelfAttention compatible with Cosmos module imports."""

        def __init__(self, causal: bool = False, softmax_scale=None, attention_dropout: float = 0.0):
            super().__init__()
            self.causal = causal
            self.softmax_scale = softmax_scale
            self.attention_dropout = attention_dropout

        def forward(self, qkv):
            # qkv shape is (B, S, 3, H, D) — split along dim=2
            q, k, v = torch.chunk(qkv, 3, dim=2)
            q = q.squeeze(2)
            k = k.squeeze(2)
            v = v.squeeze(2)
            out, _ = flash_attn_func(
                q, k, v,
                dropout_p=self.attention_dropout,
                softmax_scale=self.softmax_scale,
                causal=self.causal,
            )
            return out

    # ------------------------------------------------------------------
    # Build and register stub modules in sys.modules
    # ------------------------------------------------------------------

    flash_attn_mod = types.ModuleType("flash_attn")
    flash_attn_mod.__package__ = "flash_attn"
    flash_attn_mod.__path__ = []

    flash_attn_interface_mod = types.ModuleType("flash_attn.flash_attn_interface")
    flash_attn_interface_mod.flash_attn_func = flash_attn_func
    flash_attn_interface_mod.flash_attn_varlen_func = flash_attn_varlen_func

    flash_attn_modules_mod = types.ModuleType("flash_attn.modules")
    flash_attn_modules_mod.__package__ = "flash_attn.modules"
    flash_attn_modules_mod.__path__ = []

    flash_attn_mha_mod = types.ModuleType("flash_attn.modules.mha")
    flash_attn_mha_mod.FlashSelfAttention = FlashSelfAttention

    # Assign at top-level too for `from flash_attn import flash_attn_func`
    flash_attn_mod.flash_attn_func = flash_attn_func
    flash_attn_mod.flash_attn_varlen_func = flash_attn_varlen_func

    # Set parent references
    flash_attn_mod.flash_attn_interface = flash_attn_interface_mod
    flash_attn_modules_mod.mha = flash_attn_mha_mod
    flash_attn_mod.modules = flash_attn_modules_mod

    # Register all four in sys.modules
    sys.modules["flash_attn"] = flash_attn_mod
    sys.modules["flash_attn.flash_attn_interface"] = flash_attn_interface_mod
    sys.modules["flash_attn.modules"] = flash_attn_modules_mod
    sys.modules["flash_attn.modules.mha"] = flash_attn_mha_mod

    logger.info("patch_flash_attn: registered flash_attn stubs backed by SDPA")


# ---------------------------------------------------------------------------
# SECTION 3: patch_torch_amp
# ---------------------------------------------------------------------------

def patch_torch_amp() -> None:
    """Wrap torch.cuda.amp.autocast to ensure ROCm compatibility."""

    if not IS_ROCM:
        logger.info("CUDA detected, skipping patch_torch_amp stub")
        return

    # WHY (Blocker #3 from T001): ROCm's HIP runtime intercepts device_type='cuda'
    # in autocast, so we ensure the original autocast is called without modification.
    # This wrapper exists as a safety net for any code that might try to use
    # device_type='hip' explicitly.

    _original_autocast = torch.cuda.amp.autocast

    class RocmAutocastWrapper:
        """Wraps torch.cuda.amp.autocast, normalising device_type for ROCm."""

        def __init__(self, *args, **kwargs):
            # Replace device_type='hip' with 'cuda' before delegating
            if "device_type" in kwargs and kwargs["device_type"] == "hip":
                kwargs["device_type"] = "cuda"
            self._inner = _original_autocast(*args, **kwargs)

        def __enter__(self):
            return self._inner.__enter__()

        def __exit__(self, exc_type, exc_val, exc_tb):
            return self._inner.__exit__(exc_type, exc_val, exc_tb)

    torch.cuda.amp.autocast = RocmAutocastWrapper

    logger.info("patch_torch_amp: wrapped torch.cuda.amp.autocast with RocmAutocastWrapper")


# ---------------------------------------------------------------------------
# SECTION 4: patch_apex_stubs
# ---------------------------------------------------------------------------

def patch_apex_stubs() -> None:
    """Stub ``apex`` and ``apex.normalization`` with PyTorch fallbacks."""

    if "apex" in sys.modules:
        logger.info("apex already in sys.modules, skipping stub")
        return

    if not IS_ROCM:
        logger.info("CUDA detected, skipping patch_apex_stubs stub")
        return

    # WHY (Blocker #5 from T001): Apex FusedLayerNorm requires CUDA-specific
    # extensions not available on ROCm. torch.nn.LayerNorm is functionally
    # equivalent and works on all backends.

    apex_mod = types.ModuleType("apex")
    apex_mod.__package__ = "apex"
    apex_mod.__path__ = []

    apex_norm_mod = types.ModuleType("apex.normalization")
    apex_norm_mod.__package__ = "apex.normalization"
    apex_norm_mod.__path__ = []
    apex_norm_mod.FusedLayerNorm = nn.LayerNorm
    apex_norm_mod.FusedRMSNorm = nn.LayerNorm  # fallback alias
    apex_norm_mod.MixedFusedLayerNorm = nn.LayerNorm  # another alias used by some models

    apex_amp_mod = types.ModuleType("apex.amp")
    apex_amp_mod.__package__ = "apex.amp"

    # apex.normalization.fused_layer_norm submodule with same aliases
    apex_fln_mod = types.ModuleType("apex.normalization.fused_layer_norm")
    apex_fln_mod.__package__ = "apex.normalization.fused_layer_norm"
    apex_fln_mod.FusedLayerNorm = nn.LayerNorm
    apex_fln_mod.FusedRMSNorm = nn.LayerNorm
    apex_fln_mod.MixedFusedLayerNorm = nn.LayerNorm

    # Set parent references
    apex_mod.normalization = apex_norm_mod
    apex_mod.amp = apex_amp_mod
    apex_norm_mod.fused_layer_norm = apex_fln_mod

    # Register all in sys.modules
    sys.modules["apex"] = apex_mod
    sys.modules["apex.normalization"] = apex_norm_mod
    sys.modules["apex.amp"] = apex_amp_mod
    sys.modules["apex.normalization.fused_layer_norm"] = apex_fln_mod

    logger.info("patch_apex_stubs: registered apex stubs (FusedLayerNorm -> nn.LayerNorm)")


# ---------------------------------------------------------------------------
# SECTION 5: patch_xformers_stubs
# ---------------------------------------------------------------------------

def patch_xformers_stubs() -> None:
    """Stub ``xformers`` and ``xformers.ops`` with an SDPA-backed shim."""

    if "xformers" in sys.modules:
        logger.info("xformers already in sys.modules, skipping stub")
        return

    if not IS_ROCM:
        logger.info("CUDA detected, skipping patch_xformers_stubs stub")
        return

    # WHY (Blocker #6 from T001): xformers memory_efficient_attention uses
    # CUDA-specific kernels. SDPA provides equivalent fused attention on ROCm
    # via composable kernel backend.

    def memory_efficient_attention(query, key, value, attn_bias=None, p=0.0, scale=None):
        """xformers.ops.memory_efficient_attention backed by SDPA."""
        if scale is not None:
            query = query * scale

        # Convert attn_bias to float mask if provided and it is a tensor
        if attn_bias is not None and isinstance(attn_bias, torch.Tensor):
            attn_bias = attn_bias.to(dtype=query.dtype)

        out = F.scaled_dot_product_attention(
            query, key, value,
            attn_mask=attn_bias,
            dropout_p=p,
        )

        return out

    memory_efficient_attention_forward = memory_efficient_attention

    class LowerTriangularMask:
        """Type sentinel used by xformers for causal masking."""

    # Build and register stub modules
    xformers_mod = types.ModuleType("xformers")
    xformers_mod.__package__ = "xformers"
    xformers_mod.__path__ = []

    xformers_ops_mod = types.ModuleType("xformers.ops")
    xformers_ops_mod.__package__ = "xformers.ops"
    xformers_ops_mod.__path__ = []
    xformers_ops_mod.memory_efficient_attention = memory_efficient_attention
    xformers_ops_mod.memory_efficient_attention_forward = memory_efficient_attention_forward
    xformers_ops_mod.LowerTriangularMask = LowerTriangularMask

    xformers_ops_fmha_mod = types.ModuleType("xformers.ops.fmha")
    xformers_ops_fmha_mod.__package__ = "xformers.ops.fmha"
    xformers_ops_fmha_mod.memory_efficient_attention = memory_efficient_attention
    xformers_ops_fmha_mod.memory_efficient_attention_forward = memory_efficient_attention_forward
    xformers_ops_fmha_mod.LowerTriangularMask = LowerTriangularMask

    # Set parent references
    xformers_mod.ops = xformers_ops_mod
    xformers_ops_mod.fmha = xformers_ops_fmha_mod

    # Register all in sys.modules
    sys.modules["xformers"] = xformers_mod
    sys.modules["xformers.ops"] = xformers_ops_mod
    sys.modules["xformers.ops.fmha"] = xformers_ops_fmha_mod

    logger.info("patch_xformers_stubs: registered xformers stubs backed by SDPA")


# ---------------------------------------------------------------------------
# SECTION 6: apply_all_patches
# ---------------------------------------------------------------------------

def apply_all_patches() -> None:
    """Apply all ROCm/HIP compatibility patches.

    Must be called before any Cosmos or diffusers imports to ensure stubs are in
    sys.modules before downstream code tries to import them.
    """
    # WHY: Must be called before any Cosmos or diffusers imports to ensure stubs
    # are in sys.modules before downstream code tries to import them.

    logging.basicConfig(level=logging.INFO, format="%(name)s - %(levelname)s - %(message)s")

    logger.info(
        "apply_all_patches: IS_ROCM=%s, torch=%s, hip=%s",
        IS_ROCM,
        torch.__version__,
        getattr(torch.version, "hip", "N/A"),
    )

    if IS_ROCM:
        logger.info("Operating in ROCm mode — applying all patches")
    else:
        logger.info("Operating in CUDA mode — patches will be skipped (safe no-op)")

    patch_flash_attn()
    patch_torch_amp()
    patch_apex_stubs()
    patch_xformers_stubs()

    logger.info("apply_all_patches: complete")


# ---------------------------------------------------------------------------
# SECTION 7: __main__ block
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    apply_all_patches()
    print(f"ROCm compatibility patches applied. IS_ROCM={IS_ROCM}")
    stub_modules = [
        k for k in sorted(sys.modules)
        if any(k.startswith(p) for p in ("flash_attn", "apex", "xformers"))
    ]
    print(f"Stub modules registered: {stub_modules}")
