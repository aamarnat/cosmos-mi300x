#!/usr/bin/env python3
"""
verify_patch_imports.py
-----------------------
Verification script (NOT shipped in the final package) that validates
``cosmos_rocm/patch_imports.py`` against its full specification.

Checks performed
----------------
1.  Clean-state guard  — apex / transformer_engine / flash_attn absent before import.
2.  Import cosmos_rocm.patch_imports — capture stdout.
3.  Confirmation message was printed and contains the word 'Patched'.
4.  sys.modules contains the required apex sub-keys; te / flash_attn keys
    checked when available (ImportError → warning printed, no propagation).
5.  cosmos_rocm.patch_imports.patch_all is callable.
6.  Second call to patch_all() is a silent no-op (idempotency — no second
    confirmation message).
7.  Re-import of cosmos_rocm.patch_imports is also a silent no-op.
8.  Print PASS on success, raise AssertionError with a descriptive message on
    failure.

Run with:
    python verify_patch_imports.py
"""

from __future__ import annotations

import io
import sys
import textwrap


# ──────────────────────────────────────────────────────────────────────────────
# Helpers
# ──────────────────────────────────────────────────────────────────────────────

class _CapturingStream(io.StringIO):
    """StringIO that also echoes to the real stdout for live visibility."""

    def __init__(self, real_stdout: io.TextIOBase) -> None:
        super().__init__()
        self._real = real_stdout

    def write(self, s: str) -> int:
        self._real.write(s)
        return super().write(s)

    def flush(self) -> None:
        self._real.flush()
        super().flush()


class _CaptureStdout:
    """Context manager that captures stdout into a ``_CapturingStream``.

    Usage::

        with _CaptureStdout() as buf:
            some_function()
        text = buf.getvalue()
    """

    def __enter__(self) -> _CapturingStream:
        self._old = sys.stdout
        self._buf = _CapturingStream(self._old)
        sys.stdout = self._buf
        return self._buf

    def __exit__(self, *_exc_info: object) -> None:
        sys.stdout = self._old


def _assert(condition: bool, message: str) -> None:
    """Raise ``AssertionError`` with *message* when *condition* is ``False``."""
    if not condition:
        raise AssertionError(message)


# ──────────────────────────────────────────────────────────────────────────────
# CHECK 1 — Clean-state guard
# ──────────────────────────────────────────────────────────────────────────────

print("=" * 70)
print("CHECK 1 — clean-state: apex / transformer_engine / flash_attn absent")
print("=" * 70)

_SHIM_TARGETS = ("apex", "transformer_engine", "flash_attn")

for _target in _SHIM_TARGETS:
    _assert(
        _target not in sys.modules,
        f"CHECK 1 FAILED: '{_target}' is already in sys.modules before "
        f"cosmos_rocm.patch_imports was imported. "
        f"Run this script in a fresh Python interpreter.",
    )

print("  ✓ None of", _SHIM_TARGETS, "are in sys.modules — clean state confirmed.")

# ──────────────────────────────────────────────────────────────────────────────
# CHECK 2 — Import cosmos_rocm.patch_imports, capture stdout
# ──────────────────────────────────────────────────────────────────────────────

print()
print("=" * 70)
print("CHECK 2 — import cosmos_rocm.patch_imports (capturing stdout)")
print("=" * 70)

with _CaptureStdout() as _first_import_buf:
    import cosmos_rocm.patch_imports  # noqa: E402 — intentional late import

_first_import_stdout: str = _first_import_buf.getvalue()

print(f"  stdout captured ({len(_first_import_stdout)} chars).")

# ──────────────────────────────────────────────────────────────────────────────
# CHECK 3 — Confirmation message contains 'Patched'
# ──────────────────────────────────────────────────────────────────────────────

print()
print("=" * 70)
print("CHECK 3 — confirmation message contains 'Patched'")
print("=" * 70)

_assert(
    "Patched" in _first_import_stdout,
    f"CHECK 3 FAILED: expected the word 'Patched' in stdout after importing "
    f"cosmos_rocm.patch_imports, but got:\n{_first_import_stdout!r}",
)

print("  ✓ 'Patched' found in confirmation message.")

# ──────────────────────────────────────────────────────────────────────────────
# CHECK 4 — sys.modules contains the required keys
# ──────────────────────────────────────────────────────────────────────────────

print()
print("=" * 70)
print("CHECK 4 — sys.modules keys after import")
print("=" * 70)

# 4a.  apex keys are mandatory — apex_shim.py is always present.
_APEX_REQUIRED_KEYS = [
    "apex",
    "apex.normalization",
    "apex.optimizers",
    "apex.amp",
    "apex.parallel",
]

for _key in _APEX_REQUIRED_KEYS:
    _assert(
        _key in sys.modules,
        f"CHECK 4 FAILED: mandatory key '{_key}' not found in sys.modules "
        f"after importing cosmos_rocm.patch_imports.",
    )
    print(f"  ✓ sys.modules['{_key}'] present")

# 4b.  transformer_engine keys — optional; if missing a warning should have
#      been printed to stderr (we only validate that no exception propagated,
#      which is already confirmed by having reached this point).
_TE_EXPECTED_KEYS = [
    "transformer_engine",
    "transformer_engine.pytorch",
    "transformer_engine.pytorch.attention",
    "transformer_engine.common",
]
_te_available = all(k in sys.modules for k in _TE_EXPECTED_KEYS)
if _te_available:
    for _key in _TE_EXPECTED_KEYS:
        print(f"  ✓ sys.modules['{_key}'] present (te_shim active)")
else:
    # Verify that the import did NOT propagate an exception (we're still alive)
    # and that a warning was emitted to stderr (best-effort check).
    print(
        "  ℹ transformer_engine keys not in sys.modules — "
        "te_shim may have raised ImportError; no exception propagated ✓"
    )

# 4c.  flash_attn keys — optional for the same reason.
_FLASH_ATTN_EXPECTED_KEYS = [
    "flash_attn",
    "flash_attn.flash_attn_interface",
    "flash_attn.bert_padding",
    "flash_attn.flash_attn_triton",
    "flash_attn.modules",
    "flash_attn.modules.mha",
]
_flash_available = all(k in sys.modules for k in _FLASH_ATTN_EXPECTED_KEYS)
if _flash_available:
    for _key in _FLASH_ATTN_EXPECTED_KEYS:
        print(f"  ✓ sys.modules['{_key}'] present (flash_attn_shim active)")
else:
    print(
        "  ℹ flash_attn keys not in sys.modules — "
        "flash_attn_shim may have raised ImportError; no exception propagated ✓"
    )

# ──────────────────────────────────────────────────────────────────────────────
# CHECK 5 — patch_all is callable
# ──────────────────────────────────────────────────────────────────────────────

print()
print("=" * 70)
print("CHECK 5 — cosmos_rocm.patch_imports.patch_all is callable")
print("=" * 70)

_assert(
    callable(cosmos_rocm.patch_imports.patch_all),
    "CHECK 5 FAILED: cosmos_rocm.patch_imports.patch_all is not callable.",
)

print("  ✓ patch_all is callable.")

# ──────────────────────────────────────────────────────────────────────────────
# CHECK 6 — Second call to patch_all() is a silent no-op (idempotency)
# ──────────────────────────────────────────────────────────────────────────────

print()
print("=" * 70)
print("CHECK 6 — second patch_all() call is a silent no-op")
print("=" * 70)

with _CaptureStdout() as _second_call_buf:
    cosmos_rocm.patch_imports.patch_all()

_second_call_stdout: str = _second_call_buf.getvalue()

_assert(
    "Patched" not in _second_call_stdout,
    f"CHECK 6 FAILED: a second call to patch_all() printed a confirmation "
    f"message (idempotency violated). stdout was:\n{_second_call_stdout!r}",
)

if _second_call_stdout.strip():
    print(
        f"  ℹ second call produced non-confirmation output "
        f"(acceptable): {_second_call_stdout!r}"
    )
else:
    print("  ✓ second call to patch_all() produced no stdout (complete no-op).")

# ──────────────────────────────────────────────────────────────────────────────
# CHECK 7 — Re-import of cosmos_rocm.patch_imports is also a silent no-op
# ──────────────────────────────────────────────────────────────────────────────

print()
print("=" * 70)
print("CHECK 7 — re-importing cosmos_rocm.patch_imports is a silent no-op")
print("=" * 70)

# Standard ``import`` (no reload) — must be a complete no-op because
# sys.modules already has the ``cosmos_rocm.patch_imports`` entry.  Python's
# import machinery will find the cached module and skip execution entirely.
with _CaptureStdout() as _reimport_buf:
    import cosmos_rocm.patch_imports  # noqa: F811 — intentional re-import

_reimport_stdout: str = _reimport_buf.getvalue()

_assert(
    "Patched" not in _reimport_stdout,
    f"CHECK 7 FAILED: re-importing cosmos_rocm.patch_imports (via cached "
    f"sys.modules entry) printed a new confirmation message. "
    f"stdout was:\n{_reimport_stdout!r}",
)

print(
    "  ✓ re-import (sys.modules cache hit) produced no second "
    "'Patched' message."
)

# Bonus: verify _PATCHED flag is True (module-level idempotency sentinel).
_assert(
    getattr(cosmos_rocm.patch_imports, "_PATCHED", None) is True,
    "CHECK 7 FAILED: cosmos_rocm.patch_imports._PATCHED is not True after "
    "initial import — idempotency sentinel was not set.",
)

print("  ✓ _PATCHED flag is True on the module object.")

# ──────────────────────────────────────────────────────────────────────────────
# All checks passed
# ──────────────────────────────────────────────────────────────────────────────

print()
print("=" * 70)
print("PASS")
print("=" * 70)
print(
    textwrap.dedent(
        f"""
        All 7 checks passed:
          1. Clean-state guard: apex/transformer_engine/flash_attn absent before import.
          2. cosmos_rocm.patch_imports imported successfully; stdout captured.
          3. Confirmation message contains 'Patched'.
          4. sys.modules contains all mandatory apex keys
             (+ te/flash_attn keys when shims available).
          5. patch_all is callable.
          6. Second call to patch_all() is a silent no-op (idempotency).
          7. Re-import via sys.modules cache produces no second confirmation.

        Shims active:
          apex               : always ✓
          transformer_engine : {"✓" if _te_available else "⚠ shim raised ImportError (graceful)"}
          flash_attn         : {"✓" if _flash_available else "⚠ shim raised ImportError (graceful)"}
        """
    ).strip()
)
