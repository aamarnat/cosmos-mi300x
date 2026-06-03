"""
cosmos_rocm: ROCm/HIP compatibility shim for NVIDIA Cosmos 2.5
Patches flash-attn, apex, transformer_engine, and xformers to run on AMD MI300X.
"""
from .patch_loader import apply_all_patches
