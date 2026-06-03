#!/bin/bash
set -e

python3 - << 'EOF'
import torch
import sys

print(f"Python version: {sys.version}")
print(f"PyTorch version: {torch.__version__}")

assert torch.cuda.is_available(), "CUDA/ROCm is not available!"

gpu_count = torch.cuda.device_count()
print(f"GPU count: {gpu_count}")
for i in range(gpu_count):
    name = torch.cuda.get_device_name(i)
    mem = torch.cuda.get_device_properties(i).total_memory / (1024 ** 3)
    print(f"  GPU {i}: {name}, Memory: {mem:.2f} GB")

# Test BF16 matmul (128x128)
a = torch.randn(128, 128, dtype=torch.bfloat16, device="cuda")
b = torch.randn(128, 128, dtype=torch.bfloat16, device="cuda")
c = torch.matmul(a, b)
print(f"BF16 matmul result shape: {c.shape}, dtype: {c.dtype}")

# Test FP16 matmul (128x128)
a = torch.randn(128, 128, dtype=torch.float16, device="cuda")
b = torch.randn(128, 128, dtype=torch.float16, device="cuda")
c = torch.matmul(a, b)
print(f"FP16 matmul result shape: {c.shape}, dtype: {c.dtype}")

# Test SDPA with B=2, H=8, S=256, D=64 in BF16
from torch.nn.functional import scaled_dot_product_attention
B, H, S, D = 2, 8, 256, 64
q = torch.randn(B, H, S, D, dtype=torch.bfloat16, device="cuda")
k = torch.randn(B, H, S, D, dtype=torch.bfloat16, device="cuda")
v = torch.randn(B, H, S, D, dtype=torch.bfloat16, device="cuda")
out = scaled_dot_product_attention(q, k, v)
print(f"SDPA output shape: {out.shape}, dtype: {out.dtype}")

# Test cosmos_rocm.patch_loader.apply_all_patches()
import cosmos_rocm.patch_loader
cosmos_rocm.patch_loader.apply_all_patches()
print("cosmos_rocm patches applied successfully")

torch.cuda.synchronize()
print("All tests passed successfully!")
EOF
