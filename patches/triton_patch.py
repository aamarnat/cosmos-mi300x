"""Triton stub-patching for ROCm builds where Triton is unavailable."""

import sys
import types
import functools


def _triton_is_available():
    """Check whether Triton is fully usable on this ROCm build.

    Both 'triton' and 'triton.language' are probed because partial
    installations exist where 'import triton' succeeds but
    'triton.language' is broken or missing.  A partial install must
    be treated as unavailable to avoid silent failures at kernel
    dispatch time.
    """
    try:
        import triton
        import triton.language
        return True
    except (ImportError, ModuleNotFoundError):
        return False


def patch_triton_kernels():
    """Patch triton modules with error-raising stubs when Triton is not available on ROCm."""

    # Step 3a — Early return if Triton is genuinely available.
    if _triton_is_available():
        return []

    # Step 3b — Build triton.language stub.
    tl_stub = types.ModuleType("triton.language")

    def _tl_getattr(name):
        """Stub triton.language — all attributes resolve to no-ops since Triton is unavailable."""
        return lambda *a, **kw: None

    tl_stub.__getattr__ = _tl_getattr

    # Step 3c — Build triton stub.
    triton_stub = types.ModuleType("triton")

    def jit(fn):
        """Stub @triton.jit — raises RuntimeError on call since Triton is unavailable."""

        @functools.wraps(fn)
        def wrapper(*args, **kwargs):
            raise RuntimeError(
                f"Triton JIT kernel '{fn.__name__}' is not available on this"
                f" ROCm build; falling back to eager PyTorch ops"
            )

        return wrapper

    triton_stub.jit = jit
    triton_stub.language = tl_stub

    # Step 3d — Register in sys.modules.
    sys.modules["triton"] = triton_stub
    sys.modules["triton.language"] = tl_stub

    # Step 3e — Return list of patched module names.
    return ["triton (stub)", "triton.language (stub)"]
