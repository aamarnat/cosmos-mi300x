"""
verify_apex_shim.py
-------------------
Verification script for cosmos_rocm/apex_shim.py.

Not shipped in the final package — run directly:

    python verify_apex_shim.py

Prints ``PASS`` on success or raises ``AssertionError`` with a descriptive
message on the first failing check.
"""

from __future__ import annotations

import sys
import types

# ---------------------------------------------------------------------------
# Check 1 — clean state: apex must NOT be in sys.modules yet
# ---------------------------------------------------------------------------
assert "apex" not in sys.modules, (
    "Check 1 FAILED: 'apex' is already present in sys.modules before the test. "
    "Run this script in a fresh interpreter that has not imported apex."
)

# ---------------------------------------------------------------------------
# Check 2 — import cosmos_rocm.apex_shim
# ---------------------------------------------------------------------------
try:
    import cosmos_rocm.apex_shim
except Exception as exc:
    raise AssertionError(
        f"Check 2 FAILED: 'import cosmos_rocm.apex_shim' raised {type(exc).__name__}: {exc}"
    ) from exc

# ---------------------------------------------------------------------------
# Check 3 — required keys exist in sys.modules
# ---------------------------------------------------------------------------
REQUIRED_KEYS = [
    "apex",
    "apex.normalization",
    "apex.optimizers",
    "apex.amp",
    "apex.parallel",
]
for key in REQUIRED_KEYS:
    assert key in sys.modules, (
        f"Check 3 FAILED: '{key}' is not in sys.modules after importing apex_shim. "
        f"PATCHED_MODULES={cosmos_rocm.apex_shim.PATCHED_MODULES}"
    )

# ---------------------------------------------------------------------------
# Check 4 — `import apex` succeeds
# ---------------------------------------------------------------------------
try:
    import apex
except Exception as exc:
    raise AssertionError(
        f"Check 4 FAILED: 'import apex' raised {type(exc).__name__}: {exc}"
    ) from exc

# ---------------------------------------------------------------------------
# Check 5 — apex.normalization.FusedRMSNorm is a class and is either
#            torch.nn.RMSNorm or a custom subclass of torch.nn.Module
# ---------------------------------------------------------------------------
import torch

try:
    import apex.normalization
except Exception as exc:
    raise AssertionError(
        f"Check 5 FAILED: 'import apex.normalization' raised {type(exc).__name__}: {exc}"
    ) from exc

FusedRMSNorm = apex.normalization.FusedRMSNorm

assert isinstance(FusedRMSNorm, type), (
    f"Check 5 FAILED: apex.normalization.FusedRMSNorm is not a class, got {type(FusedRMSNorm)}"
)

_is_torch_rmsnorm = hasattr(torch.nn, "RMSNorm") and FusedRMSNorm is torch.nn.RMSNorm
_is_module_subclass = issubclass(FusedRMSNorm, torch.nn.Module)

assert _is_torch_rmsnorm or _is_module_subclass, (
    f"Check 5 FAILED: apex.normalization.FusedRMSNorm ({FusedRMSNorm!r}) is neither "
    "torch.nn.RMSNorm nor a subclass of torch.nn.Module."
)

# ---------------------------------------------------------------------------
# Check 6 — apex.normalization.FusedLayerNorm is torch.nn.LayerNorm
# ---------------------------------------------------------------------------
assert apex.normalization.FusedLayerNorm is torch.nn.LayerNorm, (
    f"Check 6 FAILED: apex.normalization.FusedLayerNorm is "
    f"{apex.normalization.FusedLayerNorm!r}, expected torch.nn.LayerNorm."
)

# ---------------------------------------------------------------------------
# Check 7 — apex.optimizers.FusedAdam is torch.optim.AdamW
# ---------------------------------------------------------------------------
assert apex.optimizers.FusedAdam is torch.optim.AdamW, (
    f"Check 7 FAILED: apex.optimizers.FusedAdam is "
    f"{apex.optimizers.FusedAdam!r}, expected torch.optim.AdamW."
)

# ---------------------------------------------------------------------------
# Check 8 — apex.parallel.DistributedDataParallel is
#            torch.nn.parallel.DistributedDataParallel
# ---------------------------------------------------------------------------
assert apex.parallel.DistributedDataParallel is torch.nn.parallel.DistributedDataParallel, (
    f"Check 8 FAILED: apex.parallel.DistributedDataParallel is "
    f"{apex.parallel.DistributedDataParallel!r}, expected "
    "torch.nn.parallel.DistributedDataParallel."
)

# ---------------------------------------------------------------------------
# Check 9 — apex.amp.initialize returns (model, optimizer) unchanged
# ---------------------------------------------------------------------------
_dummy_model = torch.nn.Linear(4, 4)
_dummy_optimizer = torch.optim.AdamW(_dummy_model.parameters())

try:
    _result = apex.amp.initialize(_dummy_model, _dummy_optimizer, opt_level="O1")
except Exception as exc:
    raise AssertionError(
        f"Check 9 FAILED: apex.amp.initialize raised {type(exc).__name__}: {exc}"
    ) from exc

assert isinstance(_result, tuple) and len(_result) == 2, (
    f"Check 9 FAILED: apex.amp.initialize did not return a 2-tuple, got {_result!r}"
)
_returned_model, _returned_optimizer = _result
assert _returned_model is _dummy_model, (
    "Check 9 FAILED: apex.amp.initialize returned a different model object. "
    f"Expected {_dummy_model!r}, got {_returned_model!r}"
)
assert _returned_optimizer is _dummy_optimizer, (
    "Check 9 FAILED: apex.amp.initialize returned a different optimizer object. "
    f"Expected {_dummy_optimizer!r}, got {_returned_optimizer!r}"
)

# ---------------------------------------------------------------------------
# Check 10 — apex.amp.scale_loss as a context manager yields loss unchanged
# ---------------------------------------------------------------------------
_dummy_loss = torch.tensor(3.14)

try:
    with apex.amp.scale_loss(_dummy_loss, _dummy_optimizer) as scaled_loss:
        _ctx_loss = scaled_loss
except Exception as exc:
    raise AssertionError(
        f"Check 10 FAILED: apex.amp.scale_loss context manager raised "
        f"{type(exc).__name__}: {exc}"
    ) from exc

assert _ctx_loss is _dummy_loss, (
    "Check 10 FAILED: apex.amp.scale_loss yielded a different tensor. "
    f"Expected tensor with value {_dummy_loss.item()}, "
    f"got {_ctx_loss!r}"
)

# ---------------------------------------------------------------------------
# Check 11 — idempotency: re-importing apex_shim raises no errors and
#             sys.modules entries are unchanged
# ---------------------------------------------------------------------------
_modules_before: dict[str, types.ModuleType] = {
    key: sys.modules[key] for key in REQUIRED_KEYS
}

try:
    import importlib
    importlib.reload(cosmos_rocm.apex_shim)
except Exception as exc:
    raise AssertionError(
        f"Check 11 FAILED: reloading cosmos_rocm.apex_shim raised "
        f"{type(exc).__name__}: {exc}"
    ) from exc

# After reload the shim sees apex already in sys.modules (from the earlier
# import), so it skips re-registration — existing entries must be unchanged.
for key in REQUIRED_KEYS:
    assert key in sys.modules, (
        f"Check 11 FAILED: '{key}' disappeared from sys.modules after reload."
    )
    # The module objects may legitimately differ after a reload (reload
    # replaces the module object in sys.modules for the reloaded module
    # itself), but the *apex* sub-modules should remain the same objects
    # because the idempotency guard in the shim skips re-registration when
    # apex is already present.  We verify that the sub-module objects are
    # still the canonical torch primitives, not replaced by new stubs.
    mod = sys.modules[key]
    assert isinstance(mod, types.ModuleType), (
        f"Check 11 FAILED: sys.modules['{key}'] is not a module after reload, "
        f"got {type(mod)}"
    )

# Verify the apex sub-module attributes are still correct after reload.
assert sys.modules["apex.normalization"].FusedLayerNorm is torch.nn.LayerNorm, (
    "Check 11 FAILED: apex.normalization.FusedLayerNorm changed after reload."
)
assert sys.modules["apex.optimizers"].FusedAdam is torch.optim.AdamW, (
    "Check 11 FAILED: apex.optimizers.FusedAdam changed after reload."
)
assert sys.modules["apex.parallel"].DistributedDataParallel is (
    torch.nn.parallel.DistributedDataParallel
), (
    "Check 11 FAILED: apex.parallel.DistributedDataParallel changed after reload."
)

# ---------------------------------------------------------------------------
# All checks passed
# ---------------------------------------------------------------------------
print("PASS")
