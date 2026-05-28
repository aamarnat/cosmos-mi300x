"""HIP compatibility shim for ROCm environments.

This module provides a lightweight patching layer that redirects
CUDA-specific calls to their HIP/ROCm equivalents at import time.
Calling ``apply_all_patches()`` (which happens automatically on
import) activates every registered compatibility patch.
"""

import importlib
import sys
import types


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _log_patch(original: str, replacement: str) -> None:
    """Log a single patch application to stdout.

    Uses ``print`` rather than ``logging`` so that patch notices are
    always visible, even before a consumer configures the logging
    subsystem (see decision D011).
    """
    print(f"[hip_compat] patching {original} → {replacement}")


def _is_module_available(name: str) -> bool:
    """Return *True* if *name* can be imported, *False* otherwise."""
    try:
        importlib.import_module(name)
        return True
    except ModuleNotFoundError:
        return False


# ---------------------------------------------------------------------------
# flash_attn shim (~40 lines)
# ---------------------------------------------------------------------------

def _patch_flash_attn() -> None:
    """Inject a fake ``flash_attn`` package when the real one is absent.

    **Why fake-module injection is needed:** Many downstream libraries
    (e.g. Cosmos, Hugging Face Transformers) contain top-level
    ``from flash_attn import flash_attn_func`` statements.  If the real
    wheel is missing, those imports fail before any fallback logic can
    run.  By registering synthetic ``types.ModuleType`` objects in
    ``sys.modules``, we make those import statements resolve to our
    SDPA-backed shims transparently — no downstream code changes required.

    The actual fallback implementations live in ``flash_attn_shim``
    (one shim file per concern, following team conventions).  This
    function only handles importability detection, fake-module wiring,
    and ``sys.modules`` registration.
    """
    # Skip if the real flash_attn wheel is already installed.
    if _is_module_available("flash_attn"):
        return

    # Import the SDPA-based replacements from our dedicated shim module.
    from flash_attn_shim import (
        _flash_attn_sdpa_fallback as flash_attn_func,
        _flash_attn_varlen_fallback as flash_attn_varlen_func,
    )

    # Build a minimal fake package hierarchy so that both of these
    # import styles work transparently in downstream code:
    #   from flash_attn import flash_attn_func
    #   from flash_attn.flash_attn_interface import flash_attn_varlen_func
    fake_root = types.ModuleType("flash_attn")
    fake_interface = types.ModuleType("flash_attn.flash_attn_interface")

    # Attach fallback functions to both the root and sub-module so that
    # any import path used by downstream code resolves correctly.
    for mod in (fake_root, fake_interface):
        mod.flash_attn_func = flash_attn_func
        mod.flash_attn_varlen_func = flash_attn_varlen_func

    # Wire the sub-module as an attribute of the root (standard Python
    # package convention) so ``flash_attn.flash_attn_interface`` works.
    fake_root.flash_attn_interface = fake_interface

    # Register in sys.modules — this is what makes ``import flash_attn``
    # succeed without a real package on disk.
    sys.modules["flash_attn"] = fake_root
    sys.modules["flash_attn.flash_attn_interface"] = fake_interface

    _log_patch(
        "flash_attn.flash_attn_func",
        "flash_attn_shim._flash_attn_sdpa_fallback (SDPA)",
    )
    _log_patch(
        "flash_attn.flash_attn_varlen_func",
        "flash_attn_shim._flash_attn_varlen_fallback (SDPA + padding mask)",
    )


# ---------------------------------------------------------------------------
# xformers shim (~60 lines)
# ---------------------------------------------------------------------------

def _patch_xformers() -> None:
    """Inject a fake ``xformers`` package when the real one is absent.

    **Why fake-module injection is needed:** Some model code contains
    top-level ``from xformers.ops import memory_efficient_attention``
    (or ``LowerTriangularMask``) statements.  On ROCm/HIP builds the
    real xformers wheel is often unavailable, so those imports fail
    immediately.  By registering synthetic ``types.ModuleType`` objects
    in ``sys.modules`` we make those import statements resolve to our
    SDPA-backed shim transparently — no downstream code changes required.
    """
    # Skip when the real xformers wheel is already installed.
    if _is_module_available("xformers.ops"):
        return

    import math
    import torch
    import torch.nn.functional as F

    # -- LowerTriangularMask stub -------------------------------------------
    # xformers uses LowerTriangularMask as a sentinel object that tells
    # memory_efficient_attention to apply a causal mask.  We expose a plain
    # Python class so that downstream ``isinstance(bias, LowerTriangularMask)``
    # checks work without the real xformers C extension.
    class LowerTriangularMask:  # noqa: D101 (stub, no public methods needed)
        """Sentinel type representing a causal lower-triangular attention mask.

        Mirrors ``xformers.ops.LowerTriangularMask`` so that code doing
        ``isinstance(attn_bias, LowerTriangularMask)`` continues to work when
        the real xformers package is absent.
        """

    # -- memory_efficient_attention fallback --------------------------------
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
        - ``LowerTriangularMask`` → ``is_causal=True``.  This is correct
          because LowerTriangularMask *is* defined as a causal mask in the
          xformers API; mapping it directly to SDPA's ``is_causal`` path
          lets the backend choose the most efficient causal kernel (e.g.
          Flash-Attention or efficient_attention on HIP) instead of
          materialising an explicit mask tensor.
        - Any ``torch.Tensor`` attn_bias → converted to a float additive
          mask and passed as ``attn_mask``.  xformers treats attn_bias as
          an additive pre-softmax bias (not a boolean mask), so we cast
          rather than fill-with-inf.
        - ``None`` → no mask.
        """
        # (B, S, H, D) → (B, H, S, D) to match SDPA's convention.
        query = query.transpose(1, 2)
        key   = key.transpose(1, 2)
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

    # -- Build fake package hierarchy --------------------------------------
    fake_xformers = types.ModuleType("xformers")
    fake_ops = types.ModuleType("xformers.ops")

    fake_ops.memory_efficient_attention = memory_efficient_attention
    fake_ops.LowerTriangularMask = LowerTriangularMask

    # Wire ops as an attribute of the root package (standard Python
    # package convention) so ``xformers.ops.X`` resolves correctly.
    fake_xformers.ops = fake_ops

    # Register in sys.modules so ``import xformers`` / ``import xformers.ops``
    # succeed without a real package on disk.
    sys.modules["xformers"] = fake_xformers
    sys.modules["xformers.ops"] = fake_ops

    _log_patch(
        "xformers.ops.memory_efficient_attention",
        "torch.nn.functional.scaled_dot_product_attention (SDPA)",
    )
    _log_patch(
        "xformers.ops.LowerTriangularMask",
        "hip_compat.LowerTriangularMask (stub sentinel class)",
    )


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------

def apply_all_patches() -> None:
    """Apply every registered HIP compatibility patch.

    This function is the single public entry point.  Individual
    patching routines will be added here in later iterations.
    """
    _patch_flash_attn()
    _patch_xformers()


# ---------------------------------------------------------------------------
# Auto-apply on import (see decision D011: import = activation).
# ---------------------------------------------------------------------------
apply_all_patches()
