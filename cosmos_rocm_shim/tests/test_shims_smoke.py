"""
cosmos_rocm_shim/tests/test_shims_smoke.py
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
Smoke-test suite that verifies all shim success criteria without requiring
a GPU, CUDA, or HIP device.

Run directly::

    python cosmos_rocm_shim/tests/test_shims_smoke.py
    # or from tests/ directory:
    python test_shims_smoke.py

Or via pytest::

    pytest cosmos_rocm_shim/tests/test_shims_smoke.py -v
"""

import sys
import os as _os

# ---------------------------------------------------------------------------
# Path bootstrap: when run directly as "python test_shims_smoke.py" from the
# tests/ sub-directory the repository root is NOT on sys.path, so
# "cosmos_rocm_shim" cannot be found.  Insert the repository root (two levels
# up from this file) so the import always works regardless of cwd.
# ---------------------------------------------------------------------------
_THIS_DIR = _os.path.dirname(_os.path.abspath(__file__))
_REPO_ROOT = _os.path.dirname(_os.path.dirname(_THIS_DIR))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import cosmos_rocm_shim  # triggers meta_path hook

# ---------------------------------------------------------------------------
# 1. transformer_engine imports
# ---------------------------------------------------------------------------

import transformer_engine.pytorch as te

lin = te.Linear(128, 128)
assert lin.weight.shape == (128, 128), (
    f"te.Linear weight shape mismatch: {lin.weight.shape}"
)

import torch

out = lin(torch.randn(2, 128))
assert out.shape == (2, 128), f"te.Linear output shape mismatch: {out.shape}"

# fp8 no-ops
with te.fp8_autocast():
    pass

with te.fp8_model_init():
    pass

# LayerNorm, RMSNorm
ln = te.LayerNorm(64)
rn = te.RMSNorm(64)

ln_out = ln(torch.randn(2, 64))
assert ln_out.shape == (2, 64), f"te.LayerNorm output shape mismatch: {ln_out.shape}"

rn_out = rn(torch.randn(2, 64))
assert rn_out.shape == (2, 64), f"te.RMSNorm output shape mismatch: {rn_out.shape}"

# ---------------------------------------------------------------------------
# 2. apex imports
# ---------------------------------------------------------------------------

import apex.normalization

frn = apex.normalization.FusedRMSNorm(128)
frn_out = frn(torch.randn(2, 128))
assert frn_out.shape == (2, 128), (
    f"apex.normalization.FusedRMSNorm output shape mismatch: {frn_out.shape}"
)

fln = apex.normalization.FusedLayerNorm(128)
fln_out = fln(torch.randn(2, 128))
assert fln_out.shape == (2, 128), (
    f"apex.normalization.FusedLayerNorm output shape mismatch: {fln_out.shape}"
)

import apex.optimizers

assert apex.optimizers.FusedAdam is torch.optim.AdamW, (
    f"apex.optimizers.FusedAdam should be torch.optim.AdamW, "
    f"got {apex.optimizers.FusedAdam}"
)

# ---------------------------------------------------------------------------
# 3. megatron imports
# ---------------------------------------------------------------------------

import megatron.core.parallel_state as ps

assert ps.get_tensor_model_parallel_rank() == 0, (
    f"Expected rank 0, got {ps.get_tensor_model_parallel_rank()}"
)
assert ps.get_tensor_model_parallel_world_size() == 1, (
    f"Expected world size 1, got {ps.get_tensor_model_parallel_world_size()}"
)
assert ps.model_parallel_is_initialized() == True, (
    "model_parallel_is_initialized() should return True"
)

from megatron.core.tensor_parallel import ColumnParallelLinear, RowParallelLinear

cpl = ColumnParallelLinear(128, 64)
out, bias = cpl(torch.randn(2, 128))
assert out.shape == (2, 64), f"ColumnParallelLinear output shape mismatch: {out.shape}"
assert bias is None, f"ColumnParallelLinear bias should be None, got {bias}"

# ---------------------------------------------------------------------------
# 4. No NVIDIA C-extension modules in sys.modules
# ---------------------------------------------------------------------------

for mod in sys.modules:
    assert not mod.startswith("transformer_engine_"), (
        f"Real TE C-extension found in sys.modules: {mod}"
    )
    assert not mod.startswith("apex._"), (
        f"Real Apex C-extension found in sys.modules: {mod}"
    )

# ---------------------------------------------------------------------------
print("ALL SMOKE TESTS PASSED")
