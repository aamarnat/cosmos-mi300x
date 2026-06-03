# patches/__init__.py
#
# Makes patches/ a proper Python package so that individual operator-patch
# modules (e.g. patches.apply_patches, patches.attention, patches.layernorm)
# can be imported with the standard `from patches.<module> import ...` syntax.
#
# WHY THIS EXISTS (T019):
#   T019 introduces a ROCm/HIP operator-patching workflow for the vera runtime.
#   Certain CUDA kernels used by the model (attention, layer-norm, etc.) have no
#   direct HIP equivalents and must be swapped out at import time with ROCm-
#   compatible implementations.  All such swap logic lives under this package so
#   it can be toggled or extended without touching core model code.
#
# PATCH MODULES IN THIS PACKAGE:
#   - apply_patches   : orchestrates which patches are applied and in what order
#   (additional operator-specific modules will be added under T019 sub-tasks)
#
# CONDITIONAL IMPORT GUARD (Rule 2 – CUDA fallback):
#   The try/except block below establishes the project-wide pattern for
#   ROCm/HIP vs. standard-CUDA builds.  On a ROCm build the sub-modules
#   register themselves when imported; on a plain CUDA build the ImportError
#   is silently caught so no patches are applied (CUDA kernels are used as-is).

"""
patches
=======
Python package that houses ROCm/HIP operator patches for the vera runtime.

Sub-modules import and register patches at load time when running on a ROCm
build.  On standard CUDA builds the import is a no-op (see the try/except
guard below).
"""

try:
    # ROCm/HIP path: sub-modules are imported (and self-register) here as they
    # are added under T019.  Currently a no-op placeholder; individual patch
    # modules will extend this block when they land.
    pass  # e.g. from patches import apply_patches  (added per sub-task)
except ImportError:
    # CUDA fallback: ROCm-specific modules are unavailable on standard CUDA
    # builds.  No patches are applied; the runtime continues with native CUDA
    # kernels.
    pass
