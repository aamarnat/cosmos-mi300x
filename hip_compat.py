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
# Public entry point
# ---------------------------------------------------------------------------

def apply_all_patches() -> None:
    """Apply every registered HIP compatibility patch.

    This function is the single public entry point.  Individual
    patching routines will be added here in later iterations.
    """
    _patch_flash_attn()


# ---------------------------------------------------------------------------
# Auto-apply on import (see decision D011: import = activation).
# ---------------------------------------------------------------------------
apply_all_patches()
