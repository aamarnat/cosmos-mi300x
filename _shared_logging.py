"""Shared logging utility for HIP compatibility shims.

This module provides ``_log_patch``, a small helper that prints a
human-readable notice whenever a compatibility patch is applied.
It lives in its own module to avoid circular imports between
``hip_compat`` and the per-concern shim files.
"""


def _log_patch(original: str, replacement: str) -> None:
    """Log a single patch application to stdout.

    Uses ``print`` rather than ``logging`` so that patch notices are
    always visible, even before a consumer configures the logging
    subsystem (see decision D011).
    """
    print(f"[hip_compat] patching {original} → {replacement}")
