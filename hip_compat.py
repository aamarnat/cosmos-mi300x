"""hip_compat – HIP/ROCm compatibility shims for PyTorch-based workloads.

This module provides a collection of monkey-patches and compatibility helpers
that smooth over behavioural differences between CUDA and HIP (ROCm) runtimes.
It is designed to be imported early in a process (e.g. from a site-customise
hook or at the top of an entry-point script) so that all subsequent imports
see a consistent environment regardless of the underlying GPU backend.

Usage::

    import hip_compat  # patches are applied automatically on import

All patches are registered through :func:`apply_all_patches`, which is called
automatically at module level.  Individual patches should use :func:`_log_patch`
to announce themselves and :func:`_is_module_available` to guard against
importing optional dependencies that may not be present.
"""

from __future__ import annotations

import importlib
import logging

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _log_patch(original: str, replacement: str) -> None:
    """Print a human-readable notice that a patch is being applied.

    Args:
        original:    Dotted name of the symbol being replaced.
        replacement: Dotted name (or description) of the replacement.
    """
    print(f"[hip_compat] patching {original} → {replacement}")


def _is_module_available(name: str) -> bool:
    """Return *True* if *name* can be successfully imported, *False* otherwise.

    The import is attempted with :func:`importlib.import_module`; any
    :exc:`ImportError` (or subclass) is silently swallowed so callers can use
    this as a simple availability guard without try/except boilerplate.

    Args:
        name: Fully-qualified module name, e.g. ``"torch.cuda"``.

    Returns:
        ``True`` when the module is importable, ``False`` otherwise.
    """
    try:
        importlib.import_module(name)
        return True
    except ImportError:
        return False


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------

def apply_all_patches() -> None:
    """Apply all HIP/ROCm compatibility patches.

    This function is the single public entry point for the module.  It will
    be extended as individual patches are implemented; for now it is an
    intentional no-op placeholder so that the call at module level is already
    in place and callers do not need to be updated later.
    """


# ---------------------------------------------------------------------------
# Auto-apply on import
# ---------------------------------------------------------------------------

apply_all_patches()
