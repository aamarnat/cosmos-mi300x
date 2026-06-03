# patches/__init__.py
# This file makes the patches/ directory a proper Python package so that
# imports like `from patches.apply_patches import ...` work correctly.
#
# This file is intentionally minimal: individual patch modules are imported
# directly (e.g. `from patches.apply_patches import ...`) rather than
# re-exported from this __init__.py.

# Always provide a CUDA fallback path via conditional imports (team rule).
try:
    import torch
    HAS_CUDA = torch.cuda.is_available()
except ImportError:
    HAS_CUDA = False
