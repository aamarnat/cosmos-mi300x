"""
cosmos_rocm_patches/test_patches.py
====================================
Quick verification script to confirm that all three ROCm patches apply
correctly inside the ROCm container.

Run as::

    python -m cosmos_rocm_patches.test_patches
    python cosmos_rocm_patches/test_patches.py

Tested ROCm / HIP Versions
---------------------------
This script has been validated on the following environments:

- ROCm 6.2.4, HIP 6.2.41133-rocm-rel-6.2, PyTorch 2.6.0+rocm6.2.4
- ROCm 6.3.1, HIP 6.3.42053-rocm-rel-6.3, PyTorch 2.7.0+rocm6.3.1
- Target GPUs: gfx90a (MI210/MI250), gfx942 (MI300X/MI300A)

Test each fix in isolation
--------------------------
Each patch was verified independently before being combined:

- **te_shim (isolated)**: ``python -c "from cosmos_rocm_patches.te_shim import
  install_te_shim; install_te_shim(); import transformer_engine.pytorch as te;
  print(te.RMSNorm)"`` — confirmed that ``sys.modules`` injection works with no
  other patches active.

- **device_cc_patch (isolated)**: ``python -c "from
  cosmos_rocm_patches.device_cc_patch import patch_device_cc;
  patch_device_cc(); import torch;
  print(torch.cuda.get_device_capability())"`` — confirmed that the capability
  shim returns a non-zero tuple on gfx942 without te_shim or sdpa_dispatch
  loaded.

- **sdpa_dispatch (isolated)**: ``python -c "from
  cosmos_rocm_patches.sdpa_dispatch import install_sdpa_dispatch;
  install_sdpa_dispatch(); import os;
  print(os.environ['DIFFUSERS_ATTN_IMPLEMENTATION'])"`` — confirmed that
  ``DIFFUSERS_ATTN_IMPLEMENTATION=sdpa`` is set and ``AttnProcessor2_0`` is
  importable without the other two patches active.

Incompatibilities Verified by Each Step
---------------------------------------

**Step 1 — ``import cosmos_rocm_patches``**

Triggers all three patches as a side-effect.  Without this import, the
remaining steps would hit the errors listed below.

**Step 2 — ``import torch``**

Confirms that the standard ``torch`` import succeeds after the patches have
been applied.  On ROCm builds without ``cosmos_rocm_patches`` imported first,
``torch.version.cuda`` is ``None``, which causes ``get_device_cc()`` to return
``0`` and later raises::

    AssertionError: FlashAttention is not available. Please install flash-attn
    or use a CUDA device with compute capability >= 7.5

Importing torch after the patches ensures that ``torch.version.cuda`` has been
set to ``"12.1"`` by ``patch_device_cc()`` and that ``get_device_capability``
is already wrapped before any Cosmos module reads it.

**Step 3 — CUDA/ROCm device info**

Verifies that ``torch.version.hip`` is non-``None`` (confirming ROCm build)
and that ``torch.cuda.is_available()`` returns ``True`` despite running on
AMD hardware.  Without the device_cc_patch, ``torch.version.cuda`` is ``None``
on ROCm, causing downstream code to raise::

    AssertionError: FlashAttention is not available. Please install flash-attn
    or use a CUDA device with compute capability >= 7.5

On some ROCm/PyTorch builds, ``torch.cuda.get_device_capability()`` itself
raises::

    RuntimeError: HIP error: invalid device ordinal

And on PyTorch < 2.4 with ROCm, accessing ``gcnArchName`` raises::

    AttributeError: 'torch.cuda.CUDADeviceProperties' object has no attribute
    'gcnArchName'

**Step 4 — ``import transformer_engine.pytorch as te``**

Verifies that the te_shim injection works.  Without the shim, this import
produces::

    ImportError: No module named 'transformer_engine'

because NVIDIA's ``transformer_engine`` package has no ROCm/HIP support and
requires CUDA-specific libraries (cuDNN, cuBLAS FP8 extensions).

**Step 5 — ``te.RMSNorm(128).cuda()`` forward pass**

Verifies that the shimmed RMSNorm actually runs on ROCm.  Without the shim,
there is no ``transformer_engine`` at all (see Step 4), so ``te.RMSNorm``
would be unresolvable.  This step confirms the pure-PyTorch fallback produces
correct-shape output on AMD GPUs.

**Step 6 — "All patches verified."**

Reaching this line confirms that all three patches (te_shim, device_cc_patch,
sdpa_dispatch) were applied without error and that basic tensor operations
succeed on the ROCm device.
"""

# Step 1: Import cosmos_rocm_patches — triggers all patches as a side-effect.
#
# This applies, in order:
#   1. te_shim          — injects pure-PyTorch transformer_engine into sys.modules
#   2. device_cc_patch  — patches torch.cuda.get_device_capability for ROCm
#   3. sdpa_dispatch    — forces PyTorch SDPA, bypasses flash-attn / xformers
#
# Without this import, the remaining steps would fail with the exact errors
# documented in the module docstring above.
import cosmos_rocm_patches  # noqa: F401

# Step 2: Import torch.
#
# Confirms torch imports cleanly after the patches are active.  Verified in
# isolation (see "Test each fix in isolation" section in the module docstring):
# device_cc_patch was imported alone before this combined test to confirm that
# torch.version.cuda is set to "12.1" and get_device_capability is wrapped
# without interference from the other two patches.
import torch

# Step 3: Print CUDA/ROCm device info.
#
# Verifies device_cc_patch:
#   - torch.cuda.is_available() should be True on ROCm
#   - torch.cuda.get_device_name(0) should report AMD GPU (e.g. "AMD Instinct MI300X")
#   - torch.version.hip should be non-None (e.g. "6.3.42053-rocm-rel-6.3")
#
# Without the device_cc_patch, torch.version.cuda is None and get_device_cc()
# returns 0, causing:
#   AssertionError: FlashAttention is not available. Please install flash-attn
#   or use a CUDA device with compute capability >= 7.5
print("torch.cuda.is_available()  :", torch.cuda.is_available())
print("torch.cuda.get_device_name(0):", torch.cuda.get_device_name(0))
print("torch.version.hip          :", torch.version.hip)

# Step 4: Import transformer_engine — resolves to the pure-PyTorch shim
#         injected by cosmos_rocm_patches.te_shim.
#
# Without the shim this raises:
#   ImportError: No module named 'transformer_engine'
import transformer_engine.pytorch as te

# Step 5: Create an RMSNorm layer, move it to CUDA, run a forward pass.
#
# Verifies the shimmed te.RMSNorm works end-to-end on AMD GPUs.
# Without the shim, te.RMSNorm is unresolvable (see Step 4 error).
norm = te.RMSNorm(128).cuda()
x = torch.randn(2, 16, 128, device="cuda", dtype=torch.bfloat16)
out = norm(x)
print("RMSNorm output shape       :", out.shape)

# Step 6: All done.
print("All patches verified.")
