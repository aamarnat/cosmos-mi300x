"""ROCm autocast shim — patches ``torch.cuda.amp.autocast`` for HIP builds."""

import functools
import warnings

import torch
from _shared_logging import _log_patch  # NOT from hip_compat — avoid circular import


class _AutocastROCmWrapper:
    """Drop-in replacement for ``torch.cuda.amp.autocast``.

    Works as both a **context manager** and a **decorator**, exactly like
    the original ``torch.cuda.amp.autocast``.  Internally delegates to
    ``torch.amp.autocast('cuda', ...)`` which is the canonical API on
    PyTorch >= 2.x and works reliably on HIP.
    """

    def __init__(self, *args, **kwargs):
        # ROCm builds may not register the old-style torch.cuda.amp.autocast
        # properly; delegate to torch.amp.autocast('cuda', ...) which works
        # reliably on HIP.
        self._args = list(args)
        self._kwargs = kwargs
        if len(self._args) == 0 and "device_type" not in self._kwargs:
            self._args.insert(0, "cuda")
        self._autocast = None  # lazily created on first use

    def _ensure_autocast(self):
        # Lazily create the underlying autocast so the wrapper can be used
        # as both context manager and decorator without double-init.
        if self._autocast is None:
            self._autocast = torch.amp.autocast(*self._args, **self._kwargs)

    def __enter__(self):
        # Delegate enter to torch.amp.autocast which handles HIP device
        # registration correctly.
        self._ensure_autocast()
        return self._autocast.__enter__()

    def __exit__(self, *exc):
        # Delegate exit to ensure autocast state is properly unwound.
        return self._autocast.__exit__(*exc)

    def __call__(self, func):
        # Decorator usage: @autocast() must return the original function
        # wrapped with autocast context, preserving signature via
        # functools.wraps.
        self._ensure_autocast()

        @functools.wraps(func)
        def wrapper(*fargs, **fkwargs):
            with self._autocast:
                return func(*fargs, **fkwargs)

        return wrapper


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
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            try:
                ctx = torch.cuda.amp.autocast(enabled=False)
                ctx.__enter__()
                ctx.__exit__(None, None, None)
            except Exception:
                pass
        old_api_deprecated = any(
            issubclass(w.category, (FutureWarning, DeprecationWarning))
            for w in caught
        )

    if not (on_rocm or old_api_deprecated):
        return

    # Monkey-patch torch.cuda.amp.autocast so downstream code using the old
    # API gets routed through torch.amp.autocast('cuda', ...), which is the
    # supported path on HIP/ROCm.
    torch.cuda.amp.autocast = _AutocastROCmWrapper
    _log_patch("autocast", "torch.cuda.amp.autocast -> _AutocastROCmWrapper")
