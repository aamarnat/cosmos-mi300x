"""
cosmos_rocm_patches — ROCm compatibility shim for Cosmos 2.5 on MI300X / gfx942.

IMPORTANT: This package **must** be imported BEFORE any cosmos or diffusers
imports.  Importing it after those packages have been loaded will have no
effect on already-resolved symbols (e.g. ``transformer_engine`` classes
cached in module-level variables).

Usage::

    import cosmos_rocm_patches  # noqa: F401  — side-effects only
    # ... now safe to import cosmos / diffusers ...
    from diffusers import Cosmos2_5PredictBasePipeline

Tested Versions
---------------
- ROCm 6.2.4, HIP 6.2.41133-rocm-rel-6.2, PyTorch 2.6.0+rocm6.2.4
- ROCm 6.3.1, HIP 6.3.42053-rocm-rel-6.3, PyTorch 2.7.0+rocm6.3.1
- Target GPUs: gfx90a (MI210/MI250), gfx942 (MI300X/MI300A)

What this package does (in order)
---------------------------------

1. **Environment-variable defaults** — Sets HIP/ROCm env-var defaults so they
   are visible to every subsequently loaded C extension and subprocess.

2. **te_shim** — Installs a pure-PyTorch ``transformer_engine`` shim so that
   cosmos code that does ``import transformer_engine as te`` gets working
   PyTorch implementations instead of raising::

       ImportError: No module named 'transformer_engine'

3. **device_cc_patch** — Patches ``get_device_cc()`` to return a sensible
   CUDA-capability tuple on ROCm by inspecting the GFX architecture string
   reported by the HIP runtime.  Without this patch, ``torch.version.cuda``
   is ``None`` on ROCm, causing ``get_device_cc()`` to return ``0`` and
   downstream code to raise::

       AssertionError: FlashAttention is not available. Please install
       flash-attn or use a CUDA device with compute capability >= 7.5

   Additionally, on some ROCm/PyTorch builds ``get_device_capability()``
   itself raises::

       RuntimeError: HIP error: invalid device ordinal

   And on PyTorch < 2.4 with ROCm, accessing ``gcnArchName`` raises::

       AttributeError: 'torch.cuda.CUDADeviceProperties' object has no
       attribute 'gcnArchName'

4. **sdpa_dispatch** — Replaces the SDPA dispatch logic so that flash-attn /
   xformers are bypassed and PyTorch's own ``scaled_dot_product_attention``
   (backed by Composable Kernel on ROCm) is always used.  Without this
   patch, ``pip install flash-attn`` fails with::

       fatal error: cuda_runtime.h: No such file or directory

   (source build) or::

       No matching distribution found for flash-attn

   (wheel mismatch).  If xformers is installed, its ROCm dispatch fails at
   runtime with::

       RuntimeError: No operator found for memory_efficient_attention_forward
       on this platform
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
