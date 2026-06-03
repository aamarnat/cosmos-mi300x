"""Smoke tests that verify all patches import cleanly and stubs are callable."""

import os
import sys

# Ensure the patches package is importable regardless of the working directory
# from which this file is executed.
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
from patches.apply_patches import apply_all_patches


def test_apply_patches_imports():
    """Import and call apply_all_patches() — must not raise any exception."""
    apply_all_patches()


def test_flash_attn_stub():
    """After applying patches, flash_attn_func must be callable and return correct shape."""
    apply_all_patches()

    import flash_attn
    from flash_attn import flash_attn_func

    # Shape: (B=2, S=4, H=8, D=64) — flash_attn (B, S, H, D) layout
    q = torch.randn(2, 4, 8, 64)
    k = torch.randn(2, 4, 8, 64)
    v = torch.randn(2, 4, 8, 64)

    out, _ = flash_attn_func(q, k, v, causal=True)

    assert out.shape == (2, 4, 8, 64), (
        f"Expected flash_attn_func output shape (2, 4, 8, 64), got {out.shape}"
    )


def test_xformers_stub():
    """After applying patches, memory_efficient_attention must return the correct shape."""
    apply_all_patches()

    import xformers.ops
    from xformers.ops import memory_efficient_attention

    # Shape: (B=1, H=8, S=4, D=64) — xformers (B, H, S, D) layout
    q = torch.randn(1, 8, 4, 64)
    k = torch.randn(1, 8, 4, 64)
    v = torch.randn(1, 8, 4, 64)

    out = memory_efficient_attention(q, k, v)

    assert out.shape == (1, 8, 4, 64), (
        f"Expected memory_efficient_attention output shape (1, 8, 4, 64), got {out.shape}"
    )


def test_apex_stub():
    """After applying patches, FusedLayerNorm must be instantiable and forward correctly."""
    apply_all_patches()

    from apex.normalization import FusedLayerNorm

    layer = FusedLayerNorm(64)
    x = torch.randn(2, 64)
    out = layer(x)

    assert out.shape == (2, 64), (
        f"Expected FusedLayerNorm output shape (2, 64), got {out.shape}"
    )


if __name__ == "__main__":
    test_apply_patches_imports()
    test_flash_attn_stub()
    test_xformers_stub()
    test_apex_stub()
    print("All patch tests passed")
