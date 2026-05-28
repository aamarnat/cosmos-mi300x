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

    The actual fallback implementations live in ``flash_attn_shim`` (one
    shim file per concern, following team conventions).  This function
    only handles importability detection, fake-module wiring, and
    ``sys.modules`` registration.
    """
    if _is_module_available("flash_attn"):
        # Real wheel is present – nothing to do.
        return

    # Import the SDPA-based replacements from the dedicated shim module.
    from flash_attn_shim import (
        _flash_attn_sdpa_fallback as flash_attn_func,
        _flash_attn_varlen_fallback as flash_attn_varlen_func,
    )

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
