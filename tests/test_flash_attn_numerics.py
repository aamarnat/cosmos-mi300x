"""Numerical verification: shimmed flash_attn_func == SDPA reference.

Run directly (no pytest required):
    python tests/test_flash_attn_numerics.py
"""

import sys
import io
import pathlib
import contextlib
import torch

# Ensure project root is on sys.path when run as a script.
_ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))


def _fail(msg: str) -> None:
    print(f"FAIL: {msg}", file=sys.stderr)
    sys.exit(1)


# ---------------------------------------------------------------------------
# Step 1 — Activate the flash_attn shim via apply_rocm_patches().
# ---------------------------------------------------------------------------
try:
    import rocm_compat
except Exception as exc:
    _fail(f"import rocm_compat raised {type(exc).__name__}: {exc}")

_buf = io.StringIO()
try:
    with contextlib.redirect_stdout(_buf):
        rocm_compat.apply_rocm_patches()
except Exception as exc:
    _fail(f"apply_rocm_patches() raised {type(exc).__name__}: {exc}")

if "flash_attn" not in sys.modules:
    _fail("flash_attn shim not found in sys.modules after apply_rocm_patches()")

# ---------------------------------------------------------------------------
# Step 2 — Build 4-head attention test tensors (batch, seqlen, nheads, headdim).
# ---------------------------------------------------------------------------
BATCH, SEQLEN, NHEADS, HEADDIM = 2, 16, 4, 64

torch.manual_seed(42)
_kw = dict(dtype=torch.float32, device="cpu")
q = torch.randn(BATCH, SEQLEN, NHEADS, HEADDIM, **_kw)
k = torch.randn(BATCH, SEQLEN, NHEADS, HEADDIM, **_kw)
v = torch.randn(BATCH, SEQLEN, NHEADS, HEADDIM, **_kw)

# ---------------------------------------------------------------------------
# Step 3 — Compute output via the shimmed flash_attn.flash_attn_func.
# ---------------------------------------------------------------------------
import flash_attn  # noqa: E402 — must import after patching

try:
    shimmed_output = flash_attn.flash_attn_func(q, k, v)
except Exception as exc:
    _fail(f"flash_attn.flash_attn_func raised {type(exc).__name__}: {exc}")

# ---------------------------------------------------------------------------
# Step 4 — Compute reference via SDPA with the same transpose convention.
#   SDPA expects (batch, nheads, seqlen, headdim); result is transposed back
#   to (batch, seqlen, nheads, headdim) to match the shim's output layout.
# ---------------------------------------------------------------------------
_q = q.transpose(1, 2)
_k = k.transpose(1, 2)
_v = v.transpose(1, 2)

_ref = torch.nn.functional.scaled_dot_product_attention(
    _q, _k, _v,
    attn_mask=None,
    dropout_p=0.0,
    is_causal=False,
    scale=HEADDIM ** -0.5,
)
reference_output = _ref.transpose(1, 2).contiguous()

# ---------------------------------------------------------------------------
# Step 5 — Assert numerical equivalence.
# ---------------------------------------------------------------------------
if not torch.allclose(shimmed_output, reference_output, atol=1e-5, rtol=1e-5):
    max_diff = (shimmed_output - reference_output).abs().max().item()
    _fail(
        f"Outputs differ: max absolute difference = {max_diff:.3e} "
        f"(tolerance atol=1e-5, rtol=1e-5)"
    )

# ---------------------------------------------------------------------------
# Step 6 — Report success.
# ---------------------------------------------------------------------------
print("PASS: flash_attn fallback is numerically equivalent to SDPA reference")
