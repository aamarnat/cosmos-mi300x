"""
cosmos_rocm/patch_imports.py
----------------------------
Single entry-point that MUST be imported before any Cosmos import.

Importing this module (or calling :func:`patch_all`) installs all three
ROCm compatibility shims into ``sys.modules`` so that subsequent imports of
``transformer_engine``, ``flash_attn``, and ``apex`` transparently resolve to
the pure-PyTorch / ROCm-native replacements provided by this package.

Usage
-----
The simplest usage is a bare import at the very top of your script, before
any Cosmos code is imported::

    import cosmos_rocm.patch_imports  # activates all shims automatically

Alternatively, call :func:`patch_all` explicitly::

    from cosmos_rocm.patch_imports import patch_all
    patch_all()

Both forms are idempotent — repeated calls or imports are safe no-ops.
"""

from __future__ import annotations

import sys

__all__ = ["patch_all"]

# ---------------------------------------------------------------------------
# Idempotency guard
# ---------------------------------------------------------------------------

#: Set to ``True`` after the first successful :func:`patch_all` call.
#: Any subsequent call or re-import of this module is a guaranteed no-op.
_PATCHED: bool = False


# ---------------------------------------------------------------------------
# Keys expected from each shim (used to build the confirmation message)
# ---------------------------------------------------------------------------

# These lists mirror what each shim registers in sys.modules.  They are
# defined here — not computed at runtime — to keep the message consistent
# regardless of import order or partial failures.

_TE_KEYS: list[str] = [
    "transformer_engine",
    "transformer_engine.pytorch",
    "transformer_engine.pytorch.attention",
    "transformer_engine.common",
]

_FLASH_ATTN_KEYS: list[str] = [
    "flash_attn",
    "flash_attn.flash_attn_interface",
    "flash_attn.bert_padding",
    "flash_attn.flash_attn_triton",
    "flash_attn.modules",
    "flash_attn.modules.mha",
]

# apex_shim is idempotent itself: it only registers keys when the real apex
# package is not already present, and exposes the actual registered set via
# ``cosmos_rocm.apex_shim.PATCHED_MODULES``.  The expected set below is used
# as a fallback when the shim did not patch anything (real apex was present).
_APEX_KEYS_EXPECTED: list[str] = [
    "apex",
    "apex.normalization",
    "apex.optimizers",
    "apex.amp",
    "apex.parallel",
]


# ---------------------------------------------------------------------------
# patch_all()
# ---------------------------------------------------------------------------

def patch_all() -> None:
    """Import and activate all three ROCm compatibility shims.

    * ``cosmos_rocm.te_shim``         → registers ``transformer_engine`` keys
    * ``cosmos_rocm.flash_attn_shim`` → registers ``flash_attn`` keys
    * ``cosmos_rocm.apex_shim``       → registers ``apex`` keys

    Idempotent: repeated calls are silent no-ops once the flag ``_PATCHED``
    has been set to ``True``.

    Each shim import is wrapped in a ``try/except ImportError`` so that a
    failure in one shim does not prevent the remaining shims from loading.
    A warning is printed for every shim that fails to import.

    On success a single confirmation line is printed listing every
    ``sys.modules`` key that was patched across all three shims.
    """
    global _PATCHED

    # ── Idempotency check ────────────────────────────────────────────────────
    if _PATCHED:
        return

    patched_keys: list[str] = []

    # ── 1.  transformer_engine shim ──────────────────────────────────────────
    try:
        import cosmos_rocm.te_shim  # noqa: F401  — side-effect: registers sys.modules keys
        # Collect the keys that are now present in sys.modules
        for key in _TE_KEYS:
            if key in sys.modules:
                patched_keys.append(key)
    except ImportError as exc:
        print(
            f"[ROCm patch_imports] WARNING: could not import cosmos_rocm.te_shim "
            f"({exc}); transformer_engine shim skipped.",
            file=sys.stderr,
        )

    # ── 2.  flash_attn shim ──────────────────────────────────────────────────
    try:
        import cosmos_rocm.flash_attn_shim  # noqa: F401  — side-effect: registers sys.modules keys
        for key in _FLASH_ATTN_KEYS:
            if key in sys.modules:
                patched_keys.append(key)
    except ImportError as exc:
        print(
            f"[ROCm patch_imports] WARNING: could not import cosmos_rocm.flash_attn_shim "
            f"({exc}); flash_attn shim skipped.",
            file=sys.stderr,
        )

    # ── 3.  apex shim ────────────────────────────────────────────────────────
    try:
        import cosmos_rocm.apex_shim  # noqa: F401  — side-effect: registers sys.modules keys

        # apex_shim exposes the exact set it registered via PATCHED_MODULES.
        # Use that authoritative list when available; fall back to the expected
        # set filtered against sys.modules when the attribute is absent.
        apex_patched: list[str] = getattr(
            cosmos_rocm.apex_shim, "PATCHED_MODULES", None
        )
        if apex_patched is not None:
            patched_keys.extend(apex_patched)
        else:
            for key in _APEX_KEYS_EXPECTED:
                if key in sys.modules:
                    patched_keys.append(key)
    except ImportError as exc:
        print(
            f"[ROCm patch_imports] WARNING: could not import cosmos_rocm.apex_shim "
            f"({exc}); apex shim skipped.",
            file=sys.stderr,
        )

    # ── Confirmation message ─────────────────────────────────────────────────
    if patched_keys:
        keys_str = ", ".join(patched_keys)
        print(f"[ROCm patch_imports] Patched modules: {keys_str}")
    else:
        print(
            "[ROCm patch_imports] WARNING: no modules were patched "
            "(all shims may have failed or been skipped).",
            file=sys.stderr,
        )

    # ── Mark as done ─────────────────────────────────────────────────────────
    _PATCHED = True


# ---------------------------------------------------------------------------
# Auto-invoke on import
# ---------------------------------------------------------------------------

patch_all()
