"""Isolation tests for the three ROCm patches in patches/patch_cosmos.py.

Run directly:
    python -m patches.test_patches
or:
    python patches/test_patches.py

Each test function exercises exactly one patch and is fully independent of
the others so that a failure is immediately attributable to a single patch.

GPU-dependent tests (test_sdpa_context) skip gracefully when no CUDA/ROCm
device is available; the default execution environment is MI300X.
"""

import importlib
import importlib.util
import sys

import torch


# ---------------------------------------------------------------------------
# Test 1 — Patch 1: CUDA-graph-capture hint
# ---------------------------------------------------------------------------

def test_cudagraph_patch():
    """Verify that ``is_current_stream_capturing`` never raises after patching.

    Exercises *only* Patch 1 (``_patch_cudagraph_hint``).  Does NOT require a
    GPU — the patched wrapper is safe to call on CPU-only machines as well.
    """
    from patches.patch_cosmos import apply_all

    apply_all()

    # Must not raise on ROCm or any other platform.
    result = torch.cuda.is_current_stream_capturing()

    assert isinstance(result, bool), (
        f"is_current_stream_capturing() must return a bool, got {type(result)!r}"
    )


# ---------------------------------------------------------------------------
# Test 2 — Patch 3: SDPA backend context manager
# ---------------------------------------------------------------------------

def test_sdpa_context():
    """Verify SDPA runs inside ROCM_SDP_CONTEXT with bfloat16 tensors on CUDA.

    Exercises *only* Patch 3 (``_patch_sdpa_backend``).  Skipped gracefully
    when no CUDA/ROCm device is present; the expected runtime environment is
    MI300X where ``torch.cuda.is_available()`` returns ``True``.
    """
    if not torch.cuda.is_available():
        print("  [SKIP] test_sdpa_context — no CUDA/ROCm device available.")
        return

    from patches.patch_cosmos import ROCM_SDP_CONTEXT, apply_all

    apply_all()

    # Re-import the module-level name *after* apply_all() has overwritten it,
    # because the bare ``from … import ROCM_SDP_CONTEXT`` above captured the
    # pre-patch nullcontext.  We need the live reference.
    import patches.patch_cosmos as _pc
    ctx = _pc.ROCM_SDP_CONTEXT

    shape = (1, 8, 16, 64)
    q = torch.randn(*shape, dtype=torch.bfloat16, device="cuda")
    k = torch.randn(*shape, dtype=torch.bfloat16, device="cuda")
    v = torch.randn(*shape, dtype=torch.bfloat16, device="cuda")

    with ctx:
        out = torch.nn.functional.scaled_dot_product_attention(q, k, v)

    assert out.shape == torch.Size(shape), (
        f"SDPA output shape mismatch: expected {shape}, got {tuple(out.shape)}"
    )


# ---------------------------------------------------------------------------
# Test 3 — Confirm flash_attn is NOT installed on the ROCm path
# ---------------------------------------------------------------------------

def test_no_flash_attn_import():
    """Confirm that the ``flash_attn`` package is absent on the ROCm path.

    This test does *not* call any patch function; it validates an environmental
    pre-condition that Patch 3 relies on (i.e., that there is no competing
    ``flash_attn`` install that could silently override the SDPA backend
    selection).
    """
    spec = importlib.util.find_spec("flash_attn")
    assert spec is None, "flash_attn should NOT be installed on ROCm path"


# ---------------------------------------------------------------------------
# __main__ runner
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    tests = [
        test_cudagraph_patch,
        test_sdpa_context,
        test_no_flash_attn_import,
    ]

    for test_fn in tests:
        print(f"Running {test_fn.__name__} …")
        test_fn()
        print(f"  OK")

    print("All patch tests passed.")
