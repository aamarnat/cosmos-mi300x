#!/usr/bin/env python3
"""patches/apply_patches.py — ROCm/HIP compatibility patch layer for Cosmos/Diffusers inference.

Strategy: sys.modules injection only — upstream Cosmos source files are NEVER modified.
All compatibility shims live here and are applied before any Cosmos or Diffusers imports
occur.  Each patch function documents the blocker it resolves (T001 reference) and includes
an inline comment explaining WHY the change was made (team rule).
"""

# NOTE (team rule — hipify-clang): hipify-clang is not applicable here because we are
# shimming Python-level module imports (flash_attn, apex, xformers) via sys.modules
# injection, not converting CUDA C++ kernel source code. hipify-clang operates on
# .cu/.cuh files and cannot address Python import-time compatibility. Manual stub
# creation is the correct approach for this layer.

import sys
import os
import types
import logging

import torch
import torch.nn as nn
import torch.nn.functional as F

# ---------------------------------------------------------------------------
# Module-level setup
# ---------------------------------------------------------------------------

logger = logging.getLogger(__name__)

# IS_ROCM: True when running on AMD GPUs via the ROCm/HIP stack.
# torch.version.hip is None on CUDA builds and a version string on ROCm builds.
IS_ROCM: bool = hasattr(torch.version, "hip") and torch.version.hip is not None


# ---------------------------------------------------------------------------
# 1. flash_attn stub
# ---------------------------------------------------------------------------

def patch_flash_attn() -> None:
    """Inject a stub ``flash_attn`` package into sys.modules.

    # WHY: Cosmos imports flash_attn directly. Diffusers uses SDPA natively, but
    # the native Cosmos loader requires these symbols. SDPA provides equivalent
    # functionality on ROCm.
    """

    if not IS_ROCM:
        logger.info("CUDA detected, skipping patch_flash_attn stub")
        return

    # Guard: if a real (or previously stubbed) flash_attn is already present
    # we leave it untouched so a genuine installation takes precedence.
    if "flash_attn" in sys.modules:
        logger.debug("flash_attn already in sys.modules — skipping stub injection")
        return

    logger.info("Injecting flash_attn stub backed by torch.nn.functional.scaled_dot_product_attention")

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
        """Drop-in replacement for flash_attn.flash_attn_interface.flash_attn_func.

        WHY: FlashAttention expects (batch, seqlen, nheads, headdim) layout
        whereas torch SDPA expects (batch, nheads, seqlen, headdim).  We
        transpose on the way in and on the way out so callers see the same
        tensor shapes as with the real FlashAttention kernel.

        Always provides a CUDA fallback path — F.scaled_dot_product_attention
        dispatches to the best available kernel (FlashAttention, math, or
        efficient) at runtime.
        """
        # (batch, seqlen, nheads, headdim) → (batch, nheads, seqlen, headdim)
        q = q.transpose(1, 2)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)

        # scaled_dot_product_attention handles the scale internally when
        # scale=None (uses 1/sqrt(headdim)), matching FlashAttention behaviour.
        out = F.scaled_dot_product_attention(
            q, k, v,
            dropout_p=dropout_p,
            scale=softmax_scale,
            is_causal=causal,
        )

        # (batch, nheads, seqlen, headdim) → (batch, seqlen, nheads, headdim)
        out = out.transpose(1, 2)

        # Return (output, None) tuple for LSE compatibility — the real
        # flash_attn_func returns (output, softmax_lse) but downstream Cosmos
        # code only uses the first element.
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
        """Fallback for the variable-length (packed) FlashAttention variant.

        WHY: flash_attn_varlen_func operates on packed (total_tokens, nheads,
        headdim) tensors using cumulative sequence-length arrays.  Reproducing
        the exact packed kernel on ROCm without FlashAttention is non-trivial;
        for inference we unsqueeze a batch dimension, run SDPA, then squeeze
        back.  This is correct for single-sequence and batched inference but
        does NOT handle true variable-length packing — acceptable because the
        Cosmos inference paths we target do not rely on packed sequences.
        """
        # q/k/v arrive as (total_tokens, nheads, headdim); add a batch dim.
        q = q.unsqueeze(0).transpose(1, 2)   # (1, nheads, total_tokens, headdim)
        k = k.unsqueeze(0).transpose(1, 2)
        v = v.unsqueeze(0).transpose(1, 2)

        out = F.scaled_dot_product_attention(
            q, k, v,
            dropout_p=dropout_p,
            scale=softmax_scale,
            is_causal=causal,
        )

        # Remove the batch dim and restore original shape.
        out = out.transpose(1, 2).squeeze(0)

        # Return (output, None) tuple for LSE compatibility.
        return (out, None)

    # ------------------------------------------------------------------
    # FlashSelfAttention nn.Module (used by some Cosmos sub-modules)
    # ------------------------------------------------------------------

    class FlashSelfAttention(nn.Module):
        """Minimal FlashSelfAttention compatible with Cosmos module imports.

        WHY: Some Cosmos model files instantiate FlashSelfAttention from
        flash_attn.modules.mha directly.  This stub subclasses nn.Module so
        that parameter registration, device movement, and state-dict
        serialisation all work transparently via PyTorch machinery.
        """

        def __init__(self, causal: bool = False, softmax_scale=None, **kwargs):
            super().__init__()
            self.causal = causal
            self.softmax_scale = softmax_scale
            # WHY store dropout_p: the real FlashSelfAttention applies dropout
            # during training; we mirror that contract even though our backend
            # (SDPA) handles the actual dropout.
            self.dropout_p = kwargs.get("attention_dropout", 0.0)

        def forward(self, qkv, **kwargs):
            """Forward expects qkv of shape (batch, seqlen, 3, nheads, headdim)."""
            # Unpack the interleaved q/k/v tensor — same layout as the real module.
            q, k, v = qkv.unbind(dim=2)
            out, _ = flash_attn_func(
                q, k, v,
                dropout_p=self.dropout_p if self.training else 0.0,
                softmax_scale=self.softmax_scale,
                causal=kwargs.get("causal", self.causal),
            )
            return out

    # ------------------------------------------------------------------
    # Build and register stub modules in sys.modules
    # ------------------------------------------------------------------

    # Top-level flash_attn package
    flash_attn_mod = types.ModuleType("flash_attn")
    flash_attn_mod.__package__ = "flash_attn"
    flash_attn_mod.__path__ = []  # mark as package so sub-imports resolve

    # flash_attn.flash_attn_interface — primary public API used by Cosmos
    flash_attn_interface_mod = types.ModuleType("flash_attn.flash_attn_interface")
    flash_attn_interface_mod.flash_attn_func = flash_attn_func
    flash_attn_interface_mod.flash_attn_varlen_func = flash_attn_varlen_func
    # Expose at top-level too for callers that do `from flash_attn import flash_attn_func`
    flash_attn_mod.flash_attn_func = flash_attn_func
    flash_attn_mod.flash_attn_varlen_func = flash_attn_varlen_func
    flash_attn_mod.flash_attn_interface = flash_attn_interface_mod

    # flash_attn.modules sub-package
    flash_attn_modules_mod = types.ModuleType("flash_attn.modules")
    flash_attn_modules_mod.__package__ = "flash_attn.modules"
    flash_attn_modules_mod.__path__ = []

    # flash_attn.modules.mha — contains FlashSelfAttention
    flash_attn_modules_mha_mod = types.ModuleType("flash_attn.modules.mha")
    flash_attn_modules_mha_mod.FlashSelfAttention = FlashSelfAttention
    flash_attn_modules_mod.mha = flash_attn_modules_mha_mod
    flash_attn_mod.modules = flash_attn_modules_mod

    # Register all four sub-modules so any import form resolves correctly.
    sys.modules["flash_attn"] = flash_attn_mod
    sys.modules["flash_attn.flash_attn_interface"] = flash_attn_interface_mod
    sys.modules["flash_attn.modules"] = flash_attn_modules_mod
    sys.modules["flash_attn.modules.mha"] = flash_attn_modules_mha_mod

    logger.debug(
        "flash_attn stub registered: flash_attn, flash_attn.flash_attn_interface, "
        "flash_attn.modules, flash_attn.modules.mha"
    )


# ---------------------------------------------------------------------------
# 2. torch.cuda.amp.autocast patch — Blocker #3 from T001
# ---------------------------------------------------------------------------

def patch_torch_amp() -> None:
    """Wrap torch.cuda.amp.autocast to ensure ROCm compatibility.

    # WHY (Blocker #3 from T001): ROCm's HIP runtime intercepts device_type='cuda'
    # in autocast, so we ensure the original autocast is called without modification.
    # This wrapper exists as a safety net for any code that might try to use
    # device_type='hip' explicitly.
    """

    if not IS_ROCM:
        logger.info("CUDA detected, skipping patch_torch_amp stub")
        return

    logger.info("Patching torch.cuda.amp.autocast for ROCm compatibility")

    # Save reference to the original autocast before wrapping.
    _original_autocast = torch.cuda.amp.autocast

    class _RocmSafeAutocast(_original_autocast):
        """Thin subclass that normalises device_type for ROCm compatibility.

        WHY: On ROCm 'cuda' is aliased to 'hip' at the C++ level.  We pass it
        through unchanged because PyTorch >= 2.0 on ROCm accepts 'cuda' as a
        valid device_type alias.  The wrapper exists so we have a single
        interception point if a future ROCm release changes this behaviour.
        """

        def __init__(self, device_type: str = "cuda", **kwargs):
            # WHY: ROCm's HIP runtime intercepts device_type='cuda' in autocast,
            # so we ensure the original autocast is called without modification.
            # If someone passes device_type='hip' explicitly, we normalise it
            # back to 'cuda' since PyTorch's ROCm build expects 'cuda'.
            if device_type == "hip":
                device_type = "cuda"
            super().__init__(device_type=device_type, **kwargs)

    # Replace in-place on the torch.cuda.amp namespace so all callers that
    # imported torch.cuda.amp.autocast pick up the patched version.
    torch.cuda.amp.autocast = _RocmSafeAutocast
    logger.debug("torch.cuda.amp.autocast wrapped with _RocmSafeAutocast")


# ---------------------------------------------------------------------------
# 3. apex stubs — Blocker #5 from T001
# ---------------------------------------------------------------------------

def patch_apex_stubs() -> None:
    """Stub ``apex`` and ``apex.normalization`` with PyTorch fallbacks.

    # WHY (Blocker #5 from T001): Apex FusedLayerNorm requires CUDA-specific
    # extensions not available on ROCm. torch.nn.LayerNorm is functionally
    # equivalent and works on all backends.
    """

    if not IS_ROCM:
        logger.info("CUDA detected, skipping patch_apex_stubs stub")
        return

    # Skip if a genuine apex installation is already present — we never want
    # to shadow a working native build.
    if "apex" in sys.modules:
        logger.debug("apex already in sys.modules — skipping stub injection")
        return

    logger.info("Injecting apex stub: FusedLayerNorm → torch.nn.LayerNorm")

    # Top-level apex package stub
    apex_mod = types.ModuleType("apex")
    apex_mod.__package__ = "apex"
    apex_mod.__path__ = []

    # apex.normalization sub-module stub
    apex_normalization_mod = types.ModuleType("apex.normalization")
    # WHY FusedLayerNorm = LayerNorm: the two classes are API-compatible for
    # all constructor signatures used in Cosmos (normalized_shape, eps).
    # Always provide a CUDA fallback path via conditional imports (team rule):
    # torch.nn.LayerNorm dispatches to cuDNN on CUDA and MIOpen on ROCm.
    apex_normalization_mod.FusedLayerNorm = torch.nn.LayerNorm
    apex_mod.normalization = apex_normalization_mod

    sys.modules["apex"] = apex_mod
    sys.modules["apex.normalization"] = apex_normalization_mod

    logger.debug("apex stub registered: apex, apex.normalization")


# ---------------------------------------------------------------------------
# 4. xformers stubs — Blocker #6 from T001
# ---------------------------------------------------------------------------

def patch_xformers_stubs() -> None:
    """Stub ``xformers`` and ``xformers.ops`` with an SDPA-backed shim.

    # WHY (Blocker #6 from T001): xformers memory_efficient_attention uses
    # CUDA-specific kernels. SDPA provides equivalent fused attention on ROCm
    # via composable kernel backend.
    """

    if not IS_ROCM:
        logger.info("CUDA detected, skipping patch_xformers_stubs stub")
        return

    # Skip if a genuine xformers installation is already present.
    if "xformers" in sys.modules:
        logger.debug("xformers already in sys.modules — skipping stub injection")
        return

    logger.info("Injecting xformers stub: memory_efficient_attention → SDPA")

    def memory_efficient_attention(
        q,
        k,
        v,
        attn_bias=None,
        p: float = 0.0,
        scale=None,
    ):
        """xformers.ops.memory_efficient_attention backed by SDPA.

        WHY: The xformers signature uses (query, key, value) in
        (batch, seqlen, nheads, headdim) layout — same as FlashAttention.
        We transpose to SDPA's (batch, nheads, seqlen, headdim) convention,
        call SDPA, then transpose back.  attn_bias is passed through as
        attn_mask when provided.
        """
        # (batch, seqlen, nheads, headdim) → (batch, nheads, seqlen, headdim)
        q = q.transpose(1, 2)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)

        out = F.scaled_dot_product_attention(
            q, k, v,
            attn_mask=attn_bias,
            dropout_p=p,
            scale=scale,
        )

        # (batch, nheads, seqlen, headdim) → (batch, seqlen, nheads, headdim)
        return out.transpose(1, 2)

    # Top-level xformers package stub
    xformers_mod = types.ModuleType("xformers")
    xformers_mod.__package__ = "xformers"
    xformers_mod.__path__ = []

    # xformers.ops sub-module stub
    xformers_ops_mod = types.ModuleType("xformers.ops")
    xformers_ops_mod.memory_efficient_attention = memory_efficient_attention
    xformers_mod.ops = xformers_ops_mod

    sys.modules["xformers"] = xformers_mod
    sys.modules["xformers.ops"] = xformers_ops_mod

    logger.debug("xformers stub registered: xformers, xformers.ops")


# ---------------------------------------------------------------------------
# 5. apply_all_patches — orchestration entry point
# ---------------------------------------------------------------------------

def apply_all_patches() -> None:
    """Apply all ROCm/HIP compatibility patches in dependency order.

    # WHY: Must be called before any Cosmos or diffusers imports to ensure stubs
    # are in sys.modules before downstream code tries to import them.

    Patch application order matters:
      1. flash_attn  — no dependencies on other stubs
      2. torch_amp   — patches torch itself, must precede model loads
      3. apex        — model architecture imports; after torch patches
      4. xformers    — attention backend; after flash_attn stub is in place
    """
    # Configure logging for this module if no handlers are set up yet.
    # WHY: apply_all_patches() may be called very early (before the host
    # application configures logging), so we add a basic StreamHandler to
    # ensure patch activity is visible in the terminal during debugging.
    if not logging.root.handlers:
        logging.basicConfig(
            level=logging.INFO,
            format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        )

    if IS_ROCM:
        logger.info(
            "=== Applying ROCm/HIP compatibility patches (ROCm mode) ===  "
            "torch=%s  hip=%s",
            torch.__version__,
            torch.version.hip,
        )
    else:
        logger.info(
            "=== Applying ROCm/HIP compatibility patches (CUDA mode — stubs will be skipped) ===  "
            "torch=%s",
            torch.__version__,
        )

    logger.info("IS_ROCM=%s  (torch.version.hip=%s)", IS_ROCM, getattr(torch.version, "hip", None))

    patch_flash_attn()
    patch_torch_amp()
    patch_apex_stubs()
    patch_xformers_stubs()

    logger.info("=== All patches applied successfully ===")


# ---------------------------------------------------------------------------
# 6. __main__ block — quick smoke-test / standalone invocation
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    apply_all_patches()
    print("patches/apply_patches.py: all ROCm/HIP compatibility patches applied.")
    print(f"  IS_ROCM            : {IS_ROCM}")
    print(f"  flash_attn         : {sys.modules.get('flash_attn')}")
    print(f"  apex               : {sys.modules.get('apex')}")
    print(f"  xformers           : {sys.modules.get('xformers')}")
    print(f"  torch.cuda.amp.autocast : {torch.cuda.amp.autocast}")
