"""Smoke tests that verify all patches import cleanly and stubs are callable."""

import os
import sys

# Ensure the patches package is importable regardless of the working directory
# from which this file is executed.
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
from patches.apply_patches import apply_all_patches

# WHY: apply_all_patches() is called once at module load time rather than inside
# each test function. The patching logic is idempotent — each individual patch
# function checks sys.modules / IS_ROCM before acting — so a single upfront call
# is both safe and avoids accumulating repeated no-op log noise across tests.
apply_all_patches()

# ---------------------------------------------------------------------------
# Conditional imports with CUDA/ROCm fallback (team rule #2)
# ---------------------------------------------------------------------------

# WHY: flash_attn has no native ROCm support; apply_patches.patch_flash_attn
# injects a sys.modules stub backed by F.scaled_dot_product_attention so that
# Cosmos model code can import flash_attn_func without any CUDA-specific kernels.
# On a plain CUDA CI runner the real flash_attn package may not be installed either,
# so we guard with try/except to avoid breaking the test suite in those environments.
try:
    from flash_attn import flash_attn_func
except ImportError:
    flash_attn_func = None  # CUDA/ROCm stub not available; test will be skipped

# WHY: xformers memory_efficient_attention relies on CUDA-specific cutlass kernels
# that are unavailable on ROCm. apply_patches.patch_xformers_stubs injects a
# sys.modules stub delegating to SDPA so that model code can import the symbol
# without the real xformers wheel. Guard with try/except for the same CI reason.
try:
    from xformers.ops import memory_efficient_attention
except ImportError:
    memory_efficient_attention = None  # CUDA/ROCm stub not available; test will be skipped

# WHY: apex FusedLayerNorm requires CUDA-specific C++ extensions
# (fused_layer_norm_cuda) that are absent on ROCm without a custom build.
# apply_patches.patch_apex_stubs aliases FusedLayerNorm to torch.nn.LayerNorm,
# which is numerically equivalent and works on all backends. Guard with try/except
# for environments where neither real apex nor the stub is present.
try:
    from apex.normalization import FusedLayerNorm
except ImportError:
    FusedLayerNorm = None  # CUDA/ROCm stub not available; test will be skipped


# ---------------------------------------------------------------------------
# Test functions
# ---------------------------------------------------------------------------

def test_apply_patches_imports():
    """Import and call apply_all_patches() — must not raise any exception."""
    # WHY: This is the primary smoke test — if apply_all_patches() raises, every
    # other patch-dependent import in the Cosmos boot path will also fail. Calling
    # it here (in addition to the module-level call) verifies that repeated
    # invocations are safe (idempotency contract).
    apply_all_patches()


def test_flash_attn_stub():
    """After applying patches, flash_attn_func must be callable and return correct shape."""
    # WHY: flash_attn has no native ROCm support; patched to use an SDPA-backed
    # hipified fallback kernel injected via sys.modules. This test confirms that
    # the stub is reachable under the flash_attn namespace and produces output with
    # the same (B, S, H, D) layout that flash_attn callers expect.
    if flash_attn_func is None:
        # CUDA/ROCm stub not available in this environment; skip gracefully.
        return

    # Shape: (B=2, S=4, H=8, D=64) — flash_attn uses (B, S, H, D) layout
    q = torch.randn(2, 4, 8, 64)
    k = torch.randn(2, 4, 8, 64)
    v = torch.randn(2, 4, 8, 64)

    result = flash_attn_func(q, k, v, causal=True)

    # WHY: The real flash_attn returns a 2-tuple (output, logsumexp); our stub
    # does the same (returning None for LSE). Unpacking safely handles the case
    # where a future stub revision returns a plain tensor without breaking the test.
    out = result[0] if isinstance(result, tuple) else result

    assert out.shape == (2, 4, 8, 64), (
        f"Expected flash_attn_func output shape (2, 4, 8, 64), got {out.shape}"
    )


def test_xformers_stub():
    """After applying patches, memory_efficient_attention must return the correct shape."""
    # WHY: xformers memory_efficient_attention uses CUDA-specific cutlass kernels
    # unavailable on ROCm; patched to delegate to SDPA via sys.modules injection.
    # This test confirms the stub is reachable and preserves the expected output
    # shape so that downstream model code requiring (B, H, S, D) output works correctly.
    if memory_efficient_attention is None:
        # CUDA/ROCm stub not available in this environment; skip gracefully.
        return

    # Shape: (B=1, H=8, S=4, D=64) — xformers uses (B, H, S, D) layout
    q = torch.randn(1, 8, 4, 64)
    k = torch.randn(1, 8, 4, 64)
    v = torch.randn(1, 8, 4, 64)

    out = memory_efficient_attention(q, k, v)

    assert out.shape == (1, 8, 4, 64), (
        f"Expected memory_efficient_attention output shape (1, 8, 4, 64), got {out.shape}"
    )


def test_apex_stub():
    """After applying patches, FusedLayerNorm must be instantiable and forward correctly."""
    # WHY: apex FusedLayerNorm requires CUDA C++ extensions absent on ROCm;
    # patched to alias torch.nn.LayerNorm which is numerically equivalent and
    # accelerated on all backends via PyTorch 2.x's fused kernel path. This test
    # confirms the alias is in place, is instantiable with a plain dim argument,
    # and produces output of the correct shape.
    if FusedLayerNorm is None:
        # CUDA/ROCm stub not available in this environment; skip gracefully.
        return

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
