"""
cosmos_rocm_patches — ROCm compatibility shim for Cosmos 2.5 on MI300X / gfx942.

IMPORTANT: This package **must** be imported BEFORE any cosmos or diffusers imports.
Importing it after those packages have been loaded will have no effect on already-resolved
symbols (e.g. `transformer_engine` classes cached in module-level variables).

Usage::

    import cosmos_rocm_patches  # noqa: F401  — side-effects only
    # ... now safe to import cosmos / diffusers ...
    from diffusers import Cosmos2_5PredictBasePipeline

What this package does (in order):
1. Sets HIP/ROCm environment-variable defaults so they are visible to every
   subsequently loaded C extension and subprocess.
2. Installs a pure-PyTorch ``transformer_engine`` shim so that cosmos code that
   does ``import transformer_engine as te`` gets working PyTorch implementations
   instead of raising ``ModuleNotFoundError``.
3. Patches ``get_device_cc()`` to return a sensible CUDA-capability integer on
   ROCm by inspecting the GFX architecture string reported by the HIP runtime.
4. Replaces the SDPA dispatch logic so that flash-attn / xformers are bypassed
   and PyTorch's own ``scaled_dot_product_attention`` (backed by Composable
   Kernel on ROCm) is always used.
"""

import os

# ---------------------------------------------------------------------------
# 1. HIP / ROCm environment-variable defaults
#    setdefault() is used so that values already set by the caller (or the
#    Docker environment) are never overwritten.
# ---------------------------------------------------------------------------
os.environ.setdefault("HSA_OVERRIDE_GFX_VERSION", "9.4.2")
os.environ.setdefault("PYTORCH_ROCM_ARCH", "gfx942")
os.environ.setdefault("PYTORCH_HIP_ALLOC_CONF", "expandable_segments:True")
os.environ.setdefault("TORCH_BLAS_PREFER_HIPBLASLT", "1")

# ---------------------------------------------------------------------------
# 2. Import the three installer functions
# ---------------------------------------------------------------------------
from .te_shim import install_te_shim                  # noqa: E402
from .device_cc_patch import patch_device_cc          # noqa: E402
from .sdpa_dispatch import install_sdpa_dispatch      # noqa: E402

# ---------------------------------------------------------------------------
# 3. Apply all patches in the required order
# ---------------------------------------------------------------------------
install_te_shim()
patch_device_cc()
install_sdpa_dispatch()

# ---------------------------------------------------------------------------
# 4. Confirmation banner
# ---------------------------------------------------------------------------
print("[cosmos_rocm_patches] All 3 ROCm patches applied: te_shim, device_cc, sdpa_dispatch")
