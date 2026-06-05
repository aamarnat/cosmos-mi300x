"""
Standalone validation script for patches/te_replacement.py.

Run with:
    python tests/test_te_replacement.py

Exits 0 if every check passes, 1 otherwise.
"""

import sys
import os

# ---------------------------------------------------------------------------
# Make sure the project root (parent of this file's directory) is on sys.path
# so that `patches.te_replacement` is importable regardless of the working
# directory from which the script is invoked.
# ---------------------------------------------------------------------------
_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

_all_passed = True


def check(label: str, ok: bool) -> None:
    """Print PASS/FAIL for *label* and update the global pass flag."""
    global _all_passed
    status = "PASS" if ok else "FAIL"
    print(f"[{status}] {label}")
    if not ok:
        _all_passed = False


def run_check(label: str, fn):
    """
    Call *fn()* and treat any exception as a failure.

    If *fn* returns a bool, that value is used as the pass/fail result;
    otherwise a clean return (no exception) counts as a pass.
    """
    try:
        result = fn()
        ok = result if isinstance(result, bool) else True
    except Exception as exc:
        print(f"         → exception: {exc}")
        ok = False
    check(label, ok)


# ===========================================================================
# 1. Import check
# ===========================================================================

print("\n=== 1. Import check ===")


def _import_all():
    from patches.te_replacement import (  # noqa: F401
        Linear,
        LayerNormLinear,
        LayerNormMLP,
        fp8_autocast,
        get_fp8_recipe,
        DelayedScaling,
    )


run_check(
    "from patches.te_replacement import Linear, LayerNormLinear, LayerNormMLP, "
    "fp8_autocast, get_fp8_recipe, DelayedScaling",
    _import_all,
)

# ---------------------------------------------------------------------------
# Import the symbols we need for the remaining checks.  If the import above
# failed we do a best-effort import here so the rest of the checks still run.
# ---------------------------------------------------------------------------
try:
    import torch
    import torch.nn.functional as F
    from patches.te_replacement import (
        Linear,
        LayerNormLinear,
        LayerNormMLP,
        fp8_autocast,
        get_fp8_recipe,
        DelayedScaling,
    )
    _imports_ok = True
except Exception:
    _imports_ok = False

# ===========================================================================
# 2. Linear
# ===========================================================================

print("\n=== 2. Linear ===")

if _imports_ok:
    run_check(
        "Linear(256, 512) creates successfully",
        lambda: Linear(256, 512) is not None,
    )

    run_check(
        "Linear(256, 512, bias=False, init_method=…, gather_output=True, "
        "sequence_parallel=False) creates successfully (extra kwargs ignored)",
        lambda: Linear(
            256, 512,
            bias=False,
            init_method=lambda x: x,
            gather_output=True,
            sequence_parallel=False,
        ) is not None,
    )

    def _linear_forward():
        m = Linear(256, 512)
        x = torch.randn(2, 10, 256)
        y = m(x)
        return y.shape == (2, 10, 512)

    run_check(
        "Linear forward: (2, 10, 256) → (2, 10, 512)",
        _linear_forward,
    )

    run_check(
        "Linear is an instance of torch.nn.Linear",
        lambda: isinstance(Linear(256, 512), torch.nn.Linear),
    )
else:
    for label in [
        "Linear(256, 512) creates successfully",
        "Linear(256, 512, bias=False, …) creates successfully",
        "Linear forward: (2, 10, 256) → (2, 10, 512)",
        "Linear is an instance of torch.nn.Linear",
    ]:
        check(label, False)

# ===========================================================================
# 3. LayerNormLinear
# ===========================================================================

print("\n=== 3. LayerNormLinear ===")

if _imports_ok:
    run_check(
        "LayerNormLinear(256, 512, bias=True, tp_size=1, some_te_kwarg='ignored') "
        "creates successfully",
        lambda: LayerNormLinear(
            256, 512, bias=True, tp_size=1, some_te_kwarg="ignored"
        ) is not None,
    )

    def _lnl_forward():
        m = LayerNormLinear(256, 512, bias=True, tp_size=1, some_te_kwarg="ignored")
        x = torch.randn(2, 10, 256)
        y = m(x)
        return y.shape == (2, 10, 512)

    run_check(
        "LayerNormLinear forward: (2, 10, 256) → (2, 10, 512)",
        _lnl_forward,
    )

    def _lnl_attrs():
        m = LayerNormLinear(256, 512)
        return hasattr(m, "layer_norm") and hasattr(m, "linear")

    run_check(
        "LayerNormLinear has .layer_norm and .linear attributes",
        _lnl_attrs,
    )
else:
    for label in [
        "LayerNormLinear(…) creates successfully",
        "LayerNormLinear forward: (2, 10, 256) → (2, 10, 512)",
        "LayerNormLinear has .layer_norm and .linear attributes",
    ]:
        check(label, False)

# ===========================================================================
# 4. LayerNormMLP
# ===========================================================================

print("\n=== 4. LayerNormMLP ===")

if _imports_ok:
    run_check(
        "LayerNormMLP(256, 1024, bias=True) creates successfully",
        lambda: LayerNormMLP(256, 1024, bias=True) is not None,
    )

    def _lnmlp_forward():
        m = LayerNormMLP(256, 1024, bias=True)
        x = torch.randn(2, 10, 256)
        y = m(x)
        return y.shape == (2, 10, 256)

    run_check(
        "LayerNormMLP forward: (2, 10, 256) → (2, 10, 256) (same shape)",
        _lnmlp_forward,
    )

    def _lnmlp_silu():
        m = LayerNormMLP(256, 1024, activation_func=F.silu)
        x = torch.randn(2, 10, 256)
        y = m(x)
        return y.shape == (2, 10, 256)

    run_check(
        "LayerNormMLP with custom activation_func=torch.nn.functional.silu works",
        _lnmlp_silu,
    )

    run_check(
        "LayerNormMLP(256, 1024, init_method=None, output_layer_init_method=None) "
        "accepts extra kwargs",
        lambda: LayerNormMLP(
            256, 1024,
            init_method=None,
            output_layer_init_method=None,
        ) is not None,
    )
else:
    for label in [
        "LayerNormMLP(256, 1024, bias=True) creates successfully",
        "LayerNormMLP forward: (2, 10, 256) → (2, 10, 256)",
        "LayerNormMLP with custom activation_func=silu works",
        "LayerNormMLP accepts extra kwargs",
    ]:
        check(label, False)

# ===========================================================================
# 5. fp8_autocast
# ===========================================================================

print("\n=== 5. fp8_autocast ===")

if _imports_ok:
    def _fp8_default():
        with fp8_autocast():
            pass

    run_check(
        "with fp8_autocast(): pass — works without error",
        _fp8_default,
    )

    def _fp8_enabled():
        with fp8_autocast(enabled=True, fp8_recipe=None):
            pass

    run_check(
        "with fp8_autocast(enabled=True, fp8_recipe=None): pass — works without error",
        _fp8_enabled,
    )
else:
    for label in [
        "with fp8_autocast(): pass",
        "with fp8_autocast(enabled=True, fp8_recipe=None): pass",
    ]:
        check(label, False)

# ===========================================================================
# 6. get_fp8_recipe
# ===========================================================================

print("\n=== 6. get_fp8_recipe ===")

if _imports_ok:
    run_check(
        "get_fp8_recipe() returns None",
        lambda: get_fp8_recipe() is None,
    )

    run_check(
        "get_fp8_recipe(margin=0, interval=1) returns None",
        lambda: get_fp8_recipe(margin=0, interval=1) is None,
    )
else:
    for label in [
        "get_fp8_recipe() returns None",
        "get_fp8_recipe(margin=0, interval=1) returns None",
    ]:
        check(label, False)

# ===========================================================================
# 7. DelayedScaling
# ===========================================================================

print("\n=== 7. DelayedScaling ===")

if _imports_ok:
    run_check(
        "DelayedScaling() creates without error",
        lambda: DelayedScaling() is not None,
    )

    run_check(
        "DelayedScaling(fp8_format='HYBRID', amax_history_len=16) creates without error",
        lambda: DelayedScaling(fp8_format="HYBRID", amax_history_len=16) is not None,
    )
else:
    for label in [
        "DelayedScaling() creates without error",
        "DelayedScaling(fp8_format='HYBRID', amax_history_len=16) creates without error",
    ]:
        check(label, False)

# ===========================================================================
# Summary
# ===========================================================================

print()
if _all_passed:
    print("All checks PASSED.")
    sys.exit(0)
else:
    print("One or more checks FAILED.")
    sys.exit(1)
