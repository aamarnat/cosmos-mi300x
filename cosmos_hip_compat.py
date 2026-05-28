"""
CUDA-to-HIP compatibility shim for Cosmos 2.5.

This module patches CUDA-specific constructs that have no direct HIP equivalent,
or whose HIP equivalents differ in behaviour/naming.  Each patch function is
responsible for a single logical concern (e.g. a missing kernel, a renamed op,
a changed API).  Patches are idempotent and tracked in `_applied_patches` so
callers can audit what was changed at runtime.

Rules enforced throughout:
  - Every replaced op carries a comment explaining *why* the substitution is needed.
  - Fallbacks that could alter numerical semantics must emit a logged WARNING rather
    than silently proceeding.
"""

import contextlib
import logging
import warnings  # used by patch helpers added later
import sys       # used by patch helpers added later
import functools
import types

import torch

logger = logging.getLogger(__name__)

# Registry of patch labels that have been successfully applied.
# Each entry is a plain string such as "patch_foo" added by the corresponding
# patch function after it completes without error.
_applied_patches: list[str] = []

# ---------------------------------------------------------------------------
# patch functions will be added here
# ---------------------------------------------------------------------------


# Replaces direct torch.cuda.amp.autocast because older PyTorch+ROCm builds
# have dtype handling bugs.
@contextlib.contextmanager
def safe_autocast(dtype: torch.dtype = torch.float16, enabled: bool = True):
    """Context manager that wraps torch autocast with graceful ROCm fallbacks.

    Attempt order:
    1. Modern API  – ``torch.amp.autocast('cuda', ...)``
    2. Legacy API  – ``torch.cuda.amp.autocast(...)``  (emits WARNING)
    3. No-op       – yields without mixed precision    (emits WARNING)
    """
    # --- attempt 1: modern API (PyTorch >= 1.10 + functional ROCm support) ---
    try:
        with torch.amp.autocast('cuda', dtype=dtype, enabled=enabled):
            yield
        return
    except (AttributeError, RuntimeError) as exc:
        # Older PyTorch+ROCm/HIP builds either lack torch.amp entirely
        # (AttributeError) or reject the 'cuda' device string at runtime
        # (RuntimeError).  Rather than propagating, we fall back to the
        # legacy API so callers are not broken by the build version.
        # Logged at WARNING because the fallback may alter numerical semantics.
        logger.warning(
            'cosmos_hip_compat: torch.amp.autocast failed (%s: %s); '
            'falling back to legacy cuda.amp API — numerical semantics may differ.',
            type(exc).__name__, exc,
        )

    # --- attempt 2: legacy cuda.amp API ---
    try:
        logger.warning(
            '# ROCm autocast: falling back to torch.cuda.amp.autocast due to'
            ' older PyTorch+ROCm build'
        )
        with torch.cuda.amp.autocast(enabled=enabled, dtype=dtype):
            yield
        return
    except (AttributeError, RuntimeError):
        pass

    # --- attempt 3: no-op, run without mixed precision ---
    logger.warning(
        '# ROCm autocast: autocast not available, running without mixed'
        ' precision'
    )
    yield


def _patch_autocast() -> None:
    """Verify ``safe_autocast`` is importable/callable and register the patch."""
    # assert is a no-op under -O; use explicit RuntimeError so this guard
    # is never silently elided in optimised builds.
    if not callable(safe_autocast):
        raise RuntimeError("safe_autocast must be callable")
    if 'safe_autocast' not in _applied_patches:
        _applied_patches.append('safe_autocast')


def _patch_xformers() -> None:
    """Inject a minimal xformers shim when the real package is unavailable on ROCm.

    xformers has no official ROCm/HIP support, so this function registers fake
    ``xformers`` and ``xformers.ops`` modules in ``sys.modules`` that redirect
    ``memory_efficient_attention`` calls to PyTorch's own SDPA kernel.  If the
    real xformers is already installed the function returns immediately without
    touching ``sys.modules``.
    """
    # --- step 1: check whether the real xformers is already available ----------
    try:
        import xformers        # noqa: F401
        import xformers.ops    # noqa: F401
        # Both imports succeeded — nothing to do.
        return
    except ImportError:
        pass

    # --- step 2a: create the top-level shim module ----------------------------
    xformers_shim = types.ModuleType('xformers')

    # --- step 2b: create the xformers.ops sub-shim ----------------------------
    xformers_ops_shim = types.ModuleType('xformers.ops')

    # --- step 2c: define the fallback attention function ----------------------
    _warned_once: list[bool] = [False]  # mutable cell so the closure can flip it

    def memory_efficient_attention(
        query,
        key,
        value,
        attn_bias=None,
        p: float = 0.0,
        scale=None,
        **kwargs,
    ):
        # Replaces xformers.ops.memory_efficient_attention because xformers has no ROCm support
        if not _warned_once[0]:
            logger.warning(
                '# ROCm fallback: xformers not available, using torch SDPA instead'
            )
            _warned_once[0] = True

        return torch.nn.functional.scaled_dot_product_attention(
            query,
            key,
            value,
            attn_mask=attn_bias,
            dropout_p=p,
            scale=scale,
        )

    # --- step 2d: attach the function to the ops sub-shim --------------------
    xformers_ops_shim.memory_efficient_attention = memory_efficient_attention

    # --- step 2e: attach ops as an attribute of the top-level shim -----------
    xformers_shim.ops = xformers_ops_shim

    # --- step 2f: register both shims in sys.modules -------------------------
    sys.modules['xformers'] = xformers_shim
    sys.modules['xformers.ops'] = xformers_ops_shim

    # --- step 3: record the patch --------------------------------------------
    if 'xformers_fallback' not in _applied_patches:
        _applied_patches.append('xformers_fallback')


def apply_all_patches() -> None:
    """Apply every CUDA-to-HIP compatibility patch in the required order.

    Call this once, as early as possible in the process lifetime (before any
    Cosmos model code is imported).  The function is idempotent: each patch
    label is recorded in `_applied_patches` only once, so calling this a
    second time will not produce duplicate audit entries.
    """
    _patch_autocast()
    _patch_xformers()

    # Additional patch calls will be inserted here, e.g.:
    #   _patch_something_else()
    #
    # Each patch helper is responsible for appending its label via:
    #   if "patch_label" not in _applied_patches:
    #       _applied_patches.append("patch_label")

    if _applied_patches:
        logger.info(
            "cosmos_hip_compat: %d patch(es) applied: %s",
            len(_applied_patches),
            ", ".join(_applied_patches),
        )
    else:
        logger.info("cosmos_hip_compat: no patches were applied.")


if __name__ == "__main__":
    logging.basicConfig(level=logging.DEBUG)  # DEBUG so smoke-test output is visible
    apply_all_patches()
    for entry in _applied_patches:
        print(entry)
