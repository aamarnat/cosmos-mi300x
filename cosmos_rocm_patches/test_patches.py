"""
cosmos_rocm_patches/test_patches.py
====================================
Quick verification script to confirm that all three ROCm patches apply
correctly inside the ROCm container.

Run as:
    python -m cosmos_rocm_patches.test_patches
or:
    python cosmos_rocm_patches/test_patches.py
"""

# Step 1: Import cosmos_rocm_patches — triggers all patches as a side-effect.
import cosmos_rocm_patches  # noqa: F401

# Step 2: Import torch.
import torch

# Step 3: Print CUDA/ROCm device info.
print("torch.cuda.is_available()  :", torch.cuda.is_available())
print("torch.cuda.get_device_name(0):", torch.cuda.get_device_name(0))
print("torch.version.hip          :", torch.version.hip)

# Step 4: Import transformer_engine — resolves to the pure-PyTorch shim
#         injected by cosmos_rocm_patches.te_shim.
import transformer_engine.pytorch as te

# Step 5: Create an RMSNorm layer, move it to CUDA, run a forward pass.
norm = te.RMSNorm(128).cuda()
x = torch.randn(2, 16, 128, device="cuda", dtype=torch.bfloat16)
out = norm(x)
print("RMSNorm output shape       :", out.shape)

# Step 6: All done.
print("All patches verified.")
