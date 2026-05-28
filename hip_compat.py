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

    The actual fallback implementations live in ``hip_xformers_shim``
    (one shim file per concern, following team conventions).  This
    function only handles importability detection, fake-module wiring,
    and ``sys.modules`` registration.
    """
    # Skip when the real xformers wheel is already installed.
    if _is_module_available("xformers.ops"):
        return

    # Import the SDPA-based replacements from our dedicated shim module.
    from hip_xformers_shim import (
        memory_efficient_attention,
        LowerTriangularMask,
    )

    # Build a minimal fake package hierarchy so that both of these
    # import styles work transparently in downstream code:
    #   from xformers.ops import memory_efficient_attention
    #   from xformers.ops import LowerTriangularMask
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
        "hip_xformers_shim.memory_efficient_attention (SDPA)",
    )
    _log_patch(
        "xformers.ops.LowerTriangularMask",
        "hip_xformers_shim.LowerTriangularMask (stub sentinel class)",
    )


# ---------------------------------------------------------------------------
# autocast shim (~40 lines)
# ---------------------------------------------------------------------------

def _patch_autocast() -> None:
    """Monkey-patch ``torch.cuda.amp.autocast`` on ROCm or when deprecated.

    **Why this patch is needed:** ROCm builds may not register the old-style
    ``torch.cuda.amp.autocast`` properly — the CUDA-specific alias can be a
    no-op or raise a ``DeprecationWarning`` (and eventually an error) on HIP.
    The canonical API since PyTorch 2.x is ``torch.amp.autocast('cuda', ...)``.
    We replace the old entry-point with a thin wrapper that delegates to the
    new one, keeping downstream code that still calls the old path working
    without modification.

    Patch conditions (either is sufficient):
    * ``torch.version.hip`` is not ``None`` — we are running on a ROCm build.
    * Calling the old API triggers a ``DeprecationWarning``.
    """
    import warnings
    try:
        import torch
    except ModuleNotFoundError:
        return  # torch not installed; nothing to patch

    # ------------------------------------------------------------------ #
    # Decide whether we need to patch.                                    #
    # ------------------------------------------------------------------ #
    on_rocm = torch.version.hip is not None

    old_api_deprecated = False
    if not on_rocm:
        # Probe the old API for deprecation warnings without actually
        # entering an autocast context (device_type alone is enough).
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            try:
                torch.cuda.amp.autocast()
            except Exception:
                pass  # errors are handled separately; we only care about warns
        old_api_deprecated = any(
            issubclass(w.category, DeprecationWarning) for w in caught
        )

    if not (on_rocm or old_api_deprecated):
        return

    # ------------------------------------------------------------------ #
    # Build and install the thin wrapper.                                  #
    # ------------------------------------------------------------------ #
    _original_autocast = torch.amp.autocast  # new canonical API

    class _AutocastROCmWrapper(_original_autocast):
        """Thin ``torch.cuda.amp.autocast`` shim backed by ``torch.amp.autocast('cuda', ...)``."""

        def __init__(self, enabled: bool = True, dtype=None, cache_enabled: bool = True):
            kwargs = {"enabled": enabled, "cache_enabled": cache_enabled}
            if dtype is not None:
                kwargs["dtype"] = dtype
            super().__init__("cuda", **kwargs)

    torch.cuda.amp.autocast = _AutocastROCmWrapper

    _log_patch(
        "torch.cuda.amp.autocast",
        "torch.amp.autocast('cuda', ...) [ROCm/deprecation shim]",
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
    _patch_autocast()


# ---------------------------------------------------------------------------
# Auto-apply on import (see decision D011: import = activation).
# ---------------------------------------------------------------------------
apply_all_patches()
