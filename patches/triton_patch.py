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
        import triton          # noqa: F401
        import triton.language  # noqa: F401
    except (ImportError, OSError):
        return False
    return True


def patch_triton_kernels():
    """Patch triton modules with error-raising stubs when Triton is not available on ROCm."""
    if _triton_is_available():
        return []

    # -- triton.language stub ------------------------------------------
    tl_stub = types.ModuleType("triton.language")

    def _tl_getattr(name):
        """Stub triton.language — raises RuntimeError because Triton is unavailable."""
        raise RuntimeError(
            f"triton.language.{name} is not available: "
            "Triton is not installed in this ROCm build."
        )

    tl_stub.__getattr__ = _tl_getattr

    # -- triton stub ---------------------------------------------------
    triton_stub = types.ModuleType("triton")
    triton_stub.__package__ = "triton"
    triton_stub.__path__ = []

    def jit(fn):
        """Stub @triton.jit — raises RuntimeError on call since Triton is unavailable."""

        @functools.wraps(fn)
        def wrapper(*args, **kwargs):
            raise RuntimeError(
                f"Triton JIT kernel '{fn.__name__}' is not available on "
                "this ROCm build; falling back to eager PyTorch ops"
            )

        return wrapper

    triton_stub.jit = jit
    triton_stub.language = tl_stub

    # -- Register stubs in sys.modules ---------------------------------
    sys.modules["triton"] = triton_stub
    sys.modules["triton.language"] = tl_stub

    return ["triton (stub)", "triton.language (stub)"]
