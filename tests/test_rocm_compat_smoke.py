"""Smoke tests for rocm_compat.

Run directly (no pytest required):
    python tests/test_rocm_compat_smoke.py
"""

import io
import sys
import pathlib
import contextlib

# Ensure project root is on sys.path when invoked as
# `python tests/test_rocm_compat_smoke.py`.
_ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))


def _fail(msg: str) -> None:
    print(f"FAIL: {msg}", file=sys.stderr)
    sys.exit(1)


def _ok(msg: str) -> None:
    print(f"ok  — {msg}")


# 1. Import rocm_compat — must not raise.
try:
    import rocm_compat
except Exception as exc:
    _fail(f"import rocm_compat raised {type(exc).__name__}: {exc}")

_ok("import rocm_compat succeeded")

# 2. Call apply_rocm_patches(); assert non-empty list returned.
buf = io.StringIO()
try:
    with contextlib.redirect_stdout(buf):
        descriptions = rocm_compat.apply_rocm_patches()
except Exception as exc:
    _fail(f"apply_rocm_patches() raised {type(exc).__name__}: {exc}")

if not isinstance(descriptions, list):
    _fail(f"apply_rocm_patches() returned {type(descriptions).__name__}, expected list")
if len(descriptions) == 0:
    _fail("apply_rocm_patches() returned an empty list")

_ok(f"apply_rocm_patches() returned {len(descriptions)} description(s)")

# 3. Verify `import flash_attn` succeeds via sys.modules shim.
try:
    import flash_attn  # noqa: F401
except ImportError as exc:
    _fail(f"'import flash_attn' failed after patching: {exc}")
if "flash_attn" not in sys.modules:
    _fail("flash_attn not found in sys.modules after patching")
_ok("import flash_attn succeeded (shim present in sys.modules)")

# 4. Verify `from apex.optimizers import FusedAdam` succeeds.
try:
    from apex.optimizers import FusedAdam  # noqa: F401
except ImportError as exc:
    _fail(f"'from apex.optimizers import FusedAdam' failed: {exc}")
if "apex.optimizers" not in sys.modules:
    _fail("apex.optimizers not found in sys.modules after patching")
if not hasattr(sys.modules["apex.optimizers"], "FusedAdam"):
    _fail("apex.optimizers shim is missing FusedAdam attribute")
_ok("from apex.optimizers import FusedAdam succeeded (shim present)")

# 5. Verify summary printout contains all expected keywords.
summary_output = buf.getvalue()
expected_keywords = ("flash_attn", "apex", "autocast", "triton")
missing = [kw for kw in expected_keywords if kw not in summary_output]
if missing:
    _fail(
        f"Summary output missing keyword(s): {missing}\n"
        f"Captured output:\n{summary_output}"
    )
_ok(f"Summary printout contains all expected keywords: {expected_keywords}")

# All checks passed.
print()
print("All smoke tests passed.")
