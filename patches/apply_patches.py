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

# WHY: torch.version.hip is None on CUDA builds and a version string (e.g. '6.0.32830')
# on ROCm builds. This single flag gates every patch so CUDA users get a safe no-op.
IS_ROCM = hasattr(torch.version, "hip") and torch.version.hip is not None


# ---------------------------------------------------------------------------
# SECTION 2: patch_flash_attn
# ---------------------------------------------------------------------------

def patch_flash_attn() -> None:
    """Inject a stub ``flash_attn`` package backed by SDPA into sys.modules."""

    # WHY (team rule — CUDA fallback path): On CUDA builds, the real flash_attn
    # package is available and preferred. Stubs are only needed on ROCm where
    # flash_attn has no native support.
    if not IS_ROCM:
        logger.info(
            "CUDA detected, skipping patch_flash_attn stub — native flash_attn will be used"
        )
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
        # WHY (Blocker #4 from T001): Cosmos imports flash_attn.flash_attn_func directly.
        # The real flash_attn package does not ship ROCm-compatible kernels. Diffusers uses
        # SDPA natively, but the native Cosmos loader requires these symbols to exist at
        # import time. PyTorch's F.scaled_dot_product_attention (SDPA) provides equivalent
        # fused attention functionality on ROCm via the composable kernel (CK) backend.

        # WHY: flash_attn uses (B, S, H, D) layout but SDPA expects (B, H, S, D)
        q = q.transpose(1, 2)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)

        if softmax_scale is not None:
            # WHY: SDPA applies 1/sqrt(d) by default; flash_attn allows caller-specified scale
            q = q * softmax_scale

        out = F.scaled_dot_product_attention(
            q, k, v,
            dropout_p=dropout_p,
            is_causal=causal,
        )

        # WHY: flash_attn uses (B, S, H, D) layout but SDPA returns (B, H, S, D)
        out = out.transpose(1, 2)

        # WHY: flash_attn returns (output, logsumexp); we return None for LSE since
        # no caller in Cosmos uses it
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
        # WHY (Blocker #4 from T001): Variable-length flash attention fallback.
        # Some Cosmos model paths call flash_attn_varlen_func for packed-sequence
        # attention. We unsqueeze to create a batch dim for SDPA since it requires
        # batched inputs.
        q = q.unsqueeze(0).transpose(1, 2)
        k = k.unsqueeze(0).transpose(1, 2)
        v = v.unsqueeze(0).transpose(1, 2)

        if softmax_scale is not None:
            # WHY: SDPA applies 1/sqrt(d) by default; flash_attn allows caller-specified scale
            q = q * softmax_scale

        out = F.scaled_dot_product_attention(
            q, k, v,
            dropout_p=dropout_p,
            is_causal=causal,
        )

        out = out.transpose(1, 2).squeeze(0)

        # WHY: flash_attn returns (output, logsumexp); we return None for LSE since
        # no caller in Cosmos uses it
        return (out, None)

    # ------------------------------------------------------------------
    # FlashSelfAttention nn.Module
    # ------------------------------------------------------------------

    class FlashSelfAttention(nn.Module):
        # WHY: Some model code imports FlashSelfAttention from flash_attn.modules.mha
        # as a drop-in self-attention layer. This stub delegates to our flash_attn_func
        # shim.
        """Minimal FlashSelfAttention compatible with Cosmos module imports."""

        def __init__(
            self,
            causal: bool = False,
            softmax_scale=None,
            attention_dropout: float = 0.0,
        ):
            super().__init__()
            self.causal = causal
            self.softmax_scale = softmax_scale
            self.attention_dropout = attention_dropout

        def forward(self, qkv):
            # WHY: qkv shape is (B, S, 3, H, D) — split along dim=2 to get q, k, v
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

    # WHY: Assign at top-level too so `from flash_attn import flash_attn_func` works
    flash_attn_mod.flash_attn_func = flash_attn_func
    flash_attn_mod.flash_attn_varlen_func = flash_attn_varlen_func

    # WHY: Parent references allow `flash_attn.flash_attn_interface` attribute access
    flash_attn_mod.flash_attn_interface = flash_attn_interface_mod
    flash_attn_modules_mod.mha = flash_attn_mha_mod
    flash_attn_mod.modules = flash_attn_modules_mod

    # WHY: sys.modules injection means 'import flash_attn' and
    # 'from flash_attn import ...' resolve to our stubs without modifying any
    # upstream source files.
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

    # WHY (team rule — CUDA fallback path): On CUDA, torch.cuda.amp.autocast
    # works natively; no wrapper needed.
    if not IS_ROCM:
        logger.info("CUDA detected, skipping patch_torch_amp stub")
        return

    # WHY (Blocker #3 from T001): ROCm's HIP runtime maps 'cuda' device operations
    # internally, but some user code or libraries may pass device_type='hip' explicitly
    # to torch.cuda.amp.autocast, which causes errors. This wrapper normalizes
    # device_type back to 'cuda' so the PyTorch autocast dispatcher handles it correctly.
    _original_autocast = torch.cuda.amp.autocast

    class RocmAutocastWrapper:
        """Wraps torch.cuda.amp.autocast, normalising device_type for ROCm."""

        def __init__(self, *args, **kwargs):
            # WHY: Replace device_type='hip' with 'cuda' before delegating so
            # the PyTorch autocast dispatcher handles it correctly on ROCm.
            if "device_type" in kwargs and kwargs["device_type"] == "hip":
                kwargs["device_type"] = "cuda"
            self._inner = _original_autocast(*args, **kwargs)

        def __enter__(self):
            return self._inner.__enter__()

        def __exit__(self, exc_type, exc_val, exc_tb):
            return self._inner.__exit__(exc_type, exc_val, exc_tb)

    torch.cuda.amp.autocast = RocmAutocastWrapper

    logger.info(
        "patch_torch_amp: wrapped torch.cuda.amp.autocast with RocmAutocastWrapper"
    )


# ---------------------------------------------------------------------------
# SECTION 4: patch_apex_stubs
# ---------------------------------------------------------------------------

def patch_apex_stubs() -> None:
    """Stub ``apex`` and ``apex.normalization`` with PyTorch fallbacks."""

    # WHY: If apex was already imported (e.g., user installed ROCm-compatible
    # apex), we respect the real package.
    if "apex" in sys.modules:
        logger.info("apex already in sys.modules, skipping stub — real apex is available")
        return

    # WHY (team rule — CUDA fallback path): On CUDA, the real apex package can be
    # installed normally.
    if not IS_ROCM:
        logger.info("CUDA detected, skipping patch_apex_stubs stub")
        return

    # WHY (Blocker #5 from T001): Apex FusedLayerNorm / FusedRMSNorm require
    # CUDA-specific C++ extensions (fused_layer_norm_cuda) that are not available
    # on ROCm without a custom build. torch.nn.LayerNorm is numerically equivalent
    # (single-kernel fused in PyTorch 2.x) and works on all backends including ROCm.

    apex_mod = types.ModuleType("apex")
    apex_mod.__package__ = "apex"
    apex_mod.__path__ = []

    apex_norm_mod = types.ModuleType("apex.normalization")
    apex_norm_mod.__package__ = "apex.normalization"
    apex_norm_mod.__path__ = []
    apex_norm_mod.FusedLayerNorm = nn.LayerNorm
    # WHY: FusedRMSNorm is used by some transformer configs; LayerNorm is a safe fallback
    apex_norm_mod.FusedRMSNorm = nn.LayerNorm
    # WHY: MixedFusedLayerNorm alias used by Megatron-LM style models
    apex_norm_mod.MixedFusedLayerNorm = nn.LayerNorm

    # WHY: Some model configs import apex.amp for mixed-precision; stub prevents ImportError
    apex_amp_mod = types.ModuleType("apex.amp")
    apex_amp_mod.__package__ = "apex.amp"

    # WHY: Some code uses 'from apex.normalization.fused_layer_norm import FusedLayerNorm'
    apex_fln_mod = types.ModuleType("apex.normalization.fused_layer_norm")
    apex_fln_mod.__package__ = "apex.normalization.fused_layer_norm"
    apex_fln_mod.FusedLayerNorm = nn.LayerNorm
    apex_fln_mod.FusedRMSNorm = nn.LayerNorm
    apex_fln_mod.MixedFusedLayerNorm = nn.LayerNorm

    # WHY: Parent references allow attribute-style access (e.g., apex.normalization)
    apex_mod.normalization = apex_norm_mod
    apex_mod.amp = apex_amp_mod
    apex_norm_mod.fused_layer_norm = apex_fln_mod

    # WHY: sys.modules injection makes 'import apex' and submodule imports resolve
    # to our stubs without modifying upstream source files.
    sys.modules["apex"] = apex_mod
    sys.modules["apex.normalization"] = apex_norm_mod
    sys.modules["apex.amp"] = apex_amp_mod
    sys.modules["apex.normalization.fused_layer_norm"] = apex_fln_mod

    logger.info(
        "patch_apex_stubs: registered apex stubs (FusedLayerNorm -> nn.LayerNorm)"
    )


# ---------------------------------------------------------------------------
# SECTION 5: patch_xformers_stubs
# ---------------------------------------------------------------------------

def patch_xformers_stubs() -> None:
    """Stub ``xformers`` and ``xformers.ops`` with an SDPA-backed shim."""

    # WHY: If xformers was already imported (e.g., user installed ROCm-compatible
    # xformers), we respect the real package.
    if "xformers" in sys.modules:
        logger.info(
            "xformers already in sys.modules, skipping stub — real xformers is available"
        )
        return

    # WHY (team rule — CUDA fallback path): On CUDA, the real xformers package is
    # available and preferred.
    if not IS_ROCM:
        logger.info("CUDA detected, skipping patch_xformers_stubs stub")
        return

    # WHY (Blocker #6 from T001): xformers memory_efficient_attention uses CUDA-specific
    # cutlass kernels. On ROCm, PyTorch's F.scaled_dot_product_attention provides equivalent
    # fused attention via the composable kernel (CK) backend, making xformers unnecessary
    # but its import symbols must still exist for code that references them.

    def memory_efficient_attention(
        query, key, value, attn_bias=None, p=0.0, scale=None
    ):
        # WHY: Drop-in replacement for xformers.ops.memory_efficient_attention, backed by SDPA
        """SDPA-backed replacement for xformers.ops.memory_efficient_attention."""
        if scale is not None:
            # WHY: xformers allows caller-specified scale; SDPA applies 1/sqrt(d) by default
            query = query * scale

        if attn_bias is not None and isinstance(attn_bias, torch.Tensor):
            # WHY: SDPA expects attn_mask as float additive mask; xformers accepts both bool and float
            attn_bias = attn_bias.to(dtype=query.dtype)

        out = F.scaled_dot_product_attention(
            query, key, value,
            attn_mask=attn_bias,
            dropout_p=p,
        )

        return out

    # WHY: Some code paths import the _forward variant explicitly
    memory_efficient_attention_forward = memory_efficient_attention

    class LowerTriangularMask:
        # WHY: Used as a type sentinel by some xformers consumers; no logic needed, just the type.
        """Type sentinel used by xformers for causal masking."""

    # WHY: Build stub module hierarchy to match xformers package structure
    xformers_mod = types.ModuleType("xformers")
    xformers_mod.__package__ = "xformers"
    xformers_mod.__path__ = []

    xformers_ops_mod = types.ModuleType("xformers.ops")
    xformers_ops_mod.__package__ = "xformers.ops"
    xformers_ops_mod.__path__ = []
    xformers_ops_mod.memory_efficient_attention = memory_efficient_attention
    xformers_ops_mod.memory_efficient_attention_forward = (
        memory_efficient_attention_forward
    )
    xformers_ops_mod.LowerTriangularMask = LowerTriangularMask

    xformers_ops_fmha_mod = types.ModuleType("xformers.ops.fmha")
    xformers_ops_fmha_mod.__package__ = "xformers.ops.fmha"
    xformers_ops_fmha_mod.memory_efficient_attention = memory_efficient_attention
    xformers_ops_fmha_mod.memory_efficient_attention_forward = (
        memory_efficient_attention_forward
    )
    xformers_ops_fmha_mod.LowerTriangularMask = LowerTriangularMask

    # WHY: Parent references allow attribute-style access (e.g., xformers.ops.fmha)
    xformers_mod.ops = xformers_ops_mod
    xformers_ops_mod.fmha = xformers_ops_fmha_mod

    # WHY: sys.modules injection makes 'import xformers' and submodule imports resolve
    # to our stubs without modifying upstream source files.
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
    # are in sys.modules before downstream code tries to import them. Order
    # matters: flash_attn first (most commonly imported), then AMP, apex, xformers.

    logging.basicConfig(
        level=logging.INFO, format="%(name)s - %(levelname)s - %(message)s"
    )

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
        k
        for k in sorted(sys.modules)
        if any(k.startswith(p) for p in ("flash_attn", "apex", "xformers"))
    ]
    print(f"Stub modules registered: {stub_modules}")
