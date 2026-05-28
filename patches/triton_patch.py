"""Triton JIT shim for ROCm/HIP environments where triton is unavailable.

Background
----------
OpenAI Triton ships pre-built only for CUDA.  On ROCm/HIP builds (or plain
CPU environments) ``import triton`` raises ``ImportError``.  This patch
registers a shim in ``sys.modules`` so that ``import triton`` and
``import triton.language`` succeed.  Calling a shimmed kernel raises a
descriptive ``RuntimeError`` — there are no silent failures.
"""

import sys
import types

# ---------------------------------------------------------------------------
# Availability probe
# ---------------------------------------------------------------------------

def _triton_is_available() -> bool:
    """Return True only when both ``triton`` and ``triton.language`` import cleanly.

    A partial Triton installation can expose the top-level package while
    ``triton.language`` is broken, so we probe both.
    """
    try:
        import triton          # noqa: F401
        import triton.language  # noqa: F401
        return True
    except Exception:
        return False

# ---------------------------------------------------------------------------
# Disabled-kernel decorator
# ---------------------------------------------------------------------------

def _make_jit_decorator():
    """Return a ``triton.jit``-compatible decorator that raises on call.

    Preserves the original function's ``__name__`` so the error message
    names the exact kernel that was invoked.
    """

    def jit(fn):
        """Shim replacing @triton.jit when Triton is unavailable on this ROCm build.

        This decorator is installed by ``patches/triton_patch.py`` because
        the real Triton JIT compiler is not present.  Calling the wrapper
        raises ``RuntimeError`` naming the offending kernel rather than
        silently producing wrong results.

        Upgrade path: install a ROCm-compatible Triton wheel (e.g.
        ``pytorch-triton-rocm``) and re-run the patching bootstrap.
        """
        kernel_name = getattr(fn, "__name__", repr(fn))

        def _disabled_kernel(*args, **kwargs):
            """Raise RuntimeError — Triton JIT is not available on this build."""
            raise RuntimeError(
                f"Triton JIT kernel '{kernel_name}' is not available on this "
                "ROCm build; falling back to eager PyTorch ops"
            )

        _disabled_kernel.__name__ = kernel_name
        _disabled_kernel.__qualname__ = getattr(fn, "__qualname__", kernel_name)
        _disabled_kernel.__doc__ = (
            f"Disabled Triton JIT kernel '{kernel_name}'. "
            "Install a ROCm-compatible Triton wheel to enable it."
        )
        _disabled_kernel.__wrapped__ = fn
        return _disabled_kernel

    jit.__name__ = "jit"
    return jit

# ---------------------------------------------------------------------------
# triton.language stub
# ---------------------------------------------------------------------------

def _make_language_stub() -> types.ModuleType:
    """Build a no-op ``triton.language`` stub module.

    Code that does ``import triton.language as tl`` references ``tl.*``
    attributes at *definition* time inside ``@triton.jit`` bodies.  Because
    our JIT decorator never compiles those bodies the attributes are never
    resolved, but the import must succeed.  This stub accepts any attribute
    access and returns ``None``, satisfying static references without masking
    logic errors that arise at actual call sites.
    """

    class _LanguageStub(types.ModuleType):
        """No-op stub for ``triton.language`` on ROCm builds without Triton.

        Any attribute lookup returns ``None``.  Kernel *definitions* can be
        imported without error; the disabled-JIT decorator ensures *calling*
        such a kernel raises a descriptive ``RuntimeError``.
        """

        def __getattr__(self, name: str):
            """Return None for any triton.language attribute access."""
            return None

    stub = _LanguageStub("triton.language")
    stub.__package__ = "triton"
    stub.__path__ = []
    return stub

# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------

def patch_triton_kernels() -> list:
    """Shim ``triton`` and ``triton.language`` when Triton is unavailable.

    Steps
    -----
    1. Probe whether ``triton`` and ``triton.language`` are both importable.
       If they are, return ``[]`` immediately (no-op).
    2. Build a shim ``triton`` module whose ``jit`` attribute is a decorator
       that raises ``RuntimeError`` (naming the kernel) when called.
    3. Build a no-op ``triton.language`` stub so that ``tl.*`` references in
       kernel bodies do not crash at import time.
    4. Register both in ``sys.modules`` so subsequent imports resolve cleanly.
    5. Return a list of strings describing every symbol that was patched.

    Returns
    -------
    list[str]
        ``[]`` when Triton is already available; otherwise
        ``["triton.jit", "triton.language"]``.

    Notes
    -----
    Calling a kernel decorated with the shim ``@triton.jit`` **always** raises
    ``RuntimeError``.  There are no silent failures.
    """
    if _triton_is_available():
        return []

    language_stub = _make_language_stub()

    triton_mod = sys.modules.get("triton") or types.ModuleType("triton")
    triton_mod.__package__ = "triton"
    triton_mod.__path__ = []          # mark as package
    triton_mod.jit = _make_jit_decorator()
    triton_mod.language = language_stub

    sys.modules["triton"] = triton_mod
    sys.modules["triton.language"] = language_stub

    return ["triton.jit", "triton.language"]
