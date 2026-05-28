"""Triton stub patch for ROCm/HIP environments where triton is unavailable.

When Triton is not installed (common on ROCm builds), this module registers
lightweight stub modules in ``sys.modules`` so that ``import triton`` and
``import triton.language`` succeed without error.  Any actual *call* to a
Triton JIT kernel raises a descriptive ``RuntimeError``.
"""

import functools
import sys
import types


def patch_triton_kernels():
    """Patch triton modules with error-raising stubs when Triton is not available on ROCm."""

    # ------------------------------------------------------------------
    # 1. Check if triton is importable and functional on ROCm.
    # ------------------------------------------------------------------
    try:
        import triton            # noqa: F401
        import triton.language   # noqa: F401
        return []
    except Exception:
        pass

    # ------------------------------------------------------------------
    # 2. triton is NOT available — build stub modules.
    # ------------------------------------------------------------------

    # --- triton stub --------------------------------------------------
    triton_stub = types.ModuleType("triton")
    triton_stub.__package__ = "triton"
    triton_stub.__path__ = []  # mark as package

    def jit(fn):
        """Stub @triton.jit — raises RuntimeError on call since Triton is unavailable."""

        @functools.wraps(fn)
        def wrapper(*args, **kwargs):
            raise RuntimeError(
                f"Triton JIT kernel '{fn.__name__}' is not available on this "
                "ROCm build; falling back to eager PyTorch ops"
            )

        return wrapper

    triton_stub.jit = jit

    # --- triton.language stub -----------------------------------------
    tl_stub = types.ModuleType("triton.language")
    tl_stub.__package__ = "triton"
    tl_stub.__path__ = []

    def _tl_getattr(name):
        """Stub triton.language — all attributes resolve to no-ops since Triton is unavailable."""
        return lambda *a, **kw: None

    tl_stub.__getattr__ = _tl_getattr

    # --- Wire language as sub-module of triton stub -------------------
    triton_stub.language = tl_stub

    # --- Register in sys.modules --------------------------------------
    sys.modules["triton"] = triton_stub
    sys.modules["triton.language"] = tl_stub

    return ["triton (stub)", "triton.language (stub)"]
