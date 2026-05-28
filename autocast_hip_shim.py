"""ROCm autocast shim — patches ``torch.cuda.amp.autocast`` for HIP builds.

On ROCm/HIP the legacy ``torch.cuda.amp.autocast`` entry-point may be
absent, broken, or deprecated.  This module provides a thin wrapper
that delegates to the canonical ``torch.amp.autocast('cuda', ...)`` API
(available since PyTorch 2.x) and a ``_patch_autocast()`` function that
installs the wrapper as ``torch.cuda.amp.autocast``.

This file is imported by ``hip_compat._patch_autocast()``; it should
**not** be imported directly by application code.
"""

import functools
import warnings

import torch

from hip_compat import _log_patch


# ---------------------------------------------------------------------------
# Wrapper class
# ---------------------------------------------------------------------------

class _AutocastROCmWrapper:
    """Drop-in replacement for ``torch.cuda.amp.autocast``.

    Works as both a **context manager** and a **decorator**, exactly like
    the original ``torch.cuda.amp.autocast``.  Internally delegates to
    ``torch.amp.autocast('cuda', ...)`` which is the canonical API on
    PyTorch ≥ 2.x and works reliably on HIP.
    """

    def __init__(self, *args, **kwargs):
        # ROCm builds may not register the old-style torch.cuda.amp.autocast
        # properly; delegate to torch.amp.autocast('cuda', ...) which works
        # reliably on HIP.
        if len(args) == 0 and "device_type" not in kwargs:
            args = ("cuda",)
        self._args = args
        self._kwargs = kwargs
        self._autocast = None  # lazily created on first use

    def __enter__(self):
        # Create the real autocast context on entry so that each `with`
        # block gets a fresh context (matches torch.cuda.amp.autocast
        # semantics where entering twice is two independent contexts).
        self._autocast = torch.amp.autocast(*self._args, **self._kwargs)
        return self._autocast.__enter__()

    def __exit__(self, *exc):
        # Delegate exit to the inner autocast so dtype/enabled state is
        # properly restored on the thread-local autocast stack.
        return self._autocast.__exit__(*exc)

    def __call__(self, func):
        # Support decorator usage: @torch.cuda.amp.autocast()
        # Create the inner autocast instance if not yet created (decorator
        # path never enters __enter__/__exit__).
        if self._autocast is None:
            self._autocast = torch.amp.autocast(*self._args, **self._kwargs)
        return self._autocast(func)


# ---------------------------------------------------------------------------
# Patch function
# ---------------------------------------------------------------------------

def _patch_autocast():
    """Replace ``torch.cuda.amp.autocast`` with ``_AutocastROCmWrapper``.

    Guard conditions (either is sufficient to trigger patching):
    * Running on a ROCm/HIP build (``torch.version.hip is not None``).
    * The old-style ``torch.cuda.amp.autocast()`` emits a
      ``FutureWarning`` or ``DeprecationWarning``.
    """
    on_rocm = getattr(torch.version, "hip", None) is not None

    old_api_deprecated = False
    if not on_rocm:
        # Probe the legacy API for deprecation / future warnings without
        # side-effects.  We only care whether a warning is raised, not
        # whether the call itself succeeds.
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            try:
                torch.cuda.amp.autocast()
            except Exception:
                pass  # errors are fine — we only inspect warnings
        old_api_deprecated = any(
            issubclass(w.category, (FutureWarning, DeprecationWarning))
            for w in caught
        )

    if not (on_rocm or old_api_deprecated):
        return  # no patch needed — old API works fine

    # Monkey-patch the old entry-point to use our wrapper.
    torch.cuda.amp.autocast = _AutocastROCmWrapper

    _log_patch("autocast", "torch.cuda.amp.autocast -> _AutocastROCmWrapper")
