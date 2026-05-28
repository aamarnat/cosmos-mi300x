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

import logging
import warnings  # used by patch helpers added later
import sys       # used by patch helpers added later
import functools

logger = logging.getLogger(__name__)

# Registry of patch labels that have been successfully applied.
# Each entry is a plain string such as "patch_foo" added by the corresponding
# patch function after it completes without error.
_applied_patches: list[str] = []

# ---------------------------------------------------------------------------
# patch functions will be added here
# ---------------------------------------------------------------------------


def apply_all_patches() -> None:
    """Apply every CUDA-to-HIP compatibility patch in the required order.

    Call this once, as early as possible in the process lifetime (before any
    Cosmos model code is imported).  The function is idempotent: each patch
    label is recorded in `_applied_patches` only once, so calling this a
    second time will not produce duplicate audit entries.
    """
    # Individual patch calls will be inserted here, e.g.:
    #   _patch_something()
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
