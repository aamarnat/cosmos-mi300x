"""
patches/apply_all_patches.py
Master orchestrator that applies all three patch families (transformer_engine,
flash_attn, apex) to the Cosmos source tree.

Usage:
    python patches/apply_all_patches.py --cosmos-src /path/to/cosmos
"""

import argparse
import re
import sys
from pathlib import Path


# ---------------------------------------------------------------------------
# Step 1 — sys.path setup
# ---------------------------------------------------------------------------
def _setup_sys_path() -> tuple:
    """Ensure the *parent* of the patches/ directory is on sys.path so that
    ``from patches.xxx import yyy`` resolves correctly regardless of CWD.

    Returns (patches_dir, patches_parent).
    """
    patches_dir = Path(__file__).resolve().parent          # …/patches
    patches_parent = patches_dir.parent                    # …/ (project root)

    if str(patches_parent) not in sys.path:
        sys.path.insert(0, str(patches_parent))

    return patches_dir, patches_parent


# ---------------------------------------------------------------------------
# Step 3 — Replacement rules: list of (old_string, new_string, label) tuples
# ---------------------------------------------------------------------------
REPLACEMENT_RULES = [
    # Transformer-engine replacements
    (
        "from transformer_engine.pytorch import Linear",
        "from patches.te_replacement import Linear",
        "TE:Linear",
    ),
    (
        "from transformer_engine.pytorch import LayerNormLinear",
        "from patches.te_replacement import LayerNormLinear",
        "TE:LayerNormLinear",
    ),
    (
        "from transformer_engine.pytorch import LayerNormMLP",
        "from patches.te_replacement import LayerNormMLP",
        "TE:LayerNormMLP",
    ),
    (
        "transformer_engine.pytorch.fp8_autocast",
        "patches.te_replacement.fp8_autocast",
        "TE:fp8_autocast",
    ),
    # Flash-attention replacements
    (
        "from flash_attn import flash_attn_func",
        "from patches.replace_flash_attn import flash_attn_func",
        "FA:flash_attn_func",
    ),
    (
        "from flash_attn.flash_attn_interface import flash_attn_varlen_func",
        "from patches.replace_flash_attn import flash_attn_varlen_func",
        "FA:flash_attn_varlen_func",
    ),
    # Apex replacements
    (
        "from apex.normalization import FusedLayerNorm",
        "from patches.remove_apex import FusedLayerNorm",
        "Apex:FusedLayerNorm",
    ),
    (
        "from apex.normalization import FusedRMSNorm",
        "from patches.remove_apex import FusedRMSNorm",
        "Apex:FusedRMSNorm",
    ),
]


# ---------------------------------------------------------------------------
# Step 4 — Comment-out rules for bare ``import transformer_engine`` lines
# ---------------------------------------------------------------------------
# Regex matches lines like ``import transformer_engine`` or
# ``import transformer_engine.pytorch`` at any indentation level.
# Lines already starting with ``#`` will NOT match (the leading ``\s*``
# does not consume ``#``), and lines containing ``patches.te_replacement``
# are explicitly skipped in the replacer callback.
_BARE_TE_IMPORT_RE = re.compile(
    r"^(\s*)(import transformer_engine.*)$",
    re.MULTILINE,
)


def _comment_out_bare_te_imports(content: str) -> str:
    """Prepend ``# [ROCm-patched] `` to any bare ``import transformer_engine``
    lines that are not already commented out and not already redirected."""

    def _replacer(match: re.Match) -> str:
        indent = match.group(1)
        rest = match.group(2)
        # Skip if already commented out (defensive — regex excludes ``#``
        # prefixed lines, but an extra guard doesn't hurt).
        if rest.lstrip().startswith("#"):
            return match.group(0)
        # Skip if this line has already been redirected to our shim
        if "patches.te_replacement" in rest:
            return match.group(0)
        return f"{indent}# [ROCm-patched] {rest}"

    return _BARE_TE_IMPORT_RE.sub(_replacer, content)


# ---------------------------------------------------------------------------
# Step 5 — Core per-file patching logic
# ---------------------------------------------------------------------------
def _patch_file(filepath: Path) -> list:
    """Apply all replacement rules and comment-out rules to *filepath*
    in-place.

    Returns a (possibly empty) list of labels for rules that were applied.
    An empty list means the file was not modified.

    **Idempotency**: each replacement rule is applied ONLY when *old* is
    present AND *new* is NOT already present.  The comment-out regex skips
    lines already prefixed with ``#``.  Running twice therefore produces
    identical file contents.
    """
    try:
        original = filepath.read_text(encoding="utf-8", errors="replace")
    except OSError as exc:
        print(f"WARNING: could not read {filepath}: {exc}")
        return []

    content = original
    applied_labels = []

    # --- String replacement rules (idempotent: skip if new already present) ---
    for old, new, label in REPLACEMENT_RULES:
        if old in content and new not in content:
            content = content.replace(old, new)
            applied_labels.append(label)

    # --- Comment-out rules for remaining bare TE imports ---
    patched = _comment_out_bare_te_imports(content)
    if patched != content:
        applied_labels.append("TE:bare-import-commented")
        content = patched

    # Write back only if something actually changed
    if content != original:
        try:
            filepath.write_text(content, encoding="utf-8")
        except OSError as exc:
            print(f"WARNING: could not write {filepath}: {exc}")
            return []

    return applied_labels


def _is_inside_patches_dir(filepath: Path) -> bool:
    """Return True if *filepath* lives inside a directory named ``patches/``.

    Uses the path parts of the *relative* path (caller must pass a path
    relative to the scan root) so that we don't accidentally match
    unrelated ``patches`` segments in the filesystem prefix.
    """
    return any(part == "patches" for part in filepath.parts)


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------
def main() -> None:
    # ---- CLI interface -------------------------------------------------------
    parser = argparse.ArgumentParser(
        description="Apply ROCm compatibility patches to the Cosmos source tree.",
    )
    parser.add_argument(
        "--cosmos-src",
        required=True,
        metavar="PATH",
        help="Root directory of the Cosmos source tree to patch.",
    )
    args = parser.parse_args()

    cosmos_src = Path(args.cosmos_src).resolve()
    if not cosmos_src.exists() or not cosmos_src.is_dir():
        print(
            f"ERROR: --cosmos-src '{args.cosmos_src}' does not exist "
            f"or is not a directory."
        )
        sys.exit(1)

    # ---- Step 1 — sys.path setup ---------------------------------------------
    patches_dir, _patches_parent = _setup_sys_path()

    # ---- Step 2 — Install sys.modules shims ----------------------------------
    from patches.remove_apex import install_apex_shim            # noqa: E402
    from patches.replace_flash_attn import install_flash_attn_shim  # noqa: E402

    install_apex_shim()
    install_flash_attn_shim()

    # ---- Step 5 — Scan and patch ---------------------------------------------
    total_patched = 0

    for filepath in sorted(cosmos_src.rglob("*.py")):
        # Skip files inside any patches/ subdirectory (don't patch ourselves)
        if _is_inside_patches_dir(filepath.relative_to(cosmos_src)):
            continue

        applied = _patch_file(filepath)
        if applied:
            print(f"PATCHED: {filepath} — {', '.join(applied)}")
            total_patched += 1

    # ---- Step 6 — Ensure patches/__init__.py exists --------------------------
    init_py = patches_dir / "__init__.py"
    if not init_py.exists():
        init_py.write_text(
            '"""ROCm compatibility patches for Cosmos'
            " — transformer_engine, flash_attn, and apex replacements."
            '"""\n',
            encoding="utf-8",
        )
        print(f"CREATED: {init_py}")

    # ---- Step 7 — Symlink patches/ into Cosmos tree --------------------------
    cosmos_patches_link = cosmos_src / "patches"

    if cosmos_patches_link.is_symlink():
        current_target = cosmos_patches_link.resolve()
        if current_target == patches_dir:
            # Already pointing at the right place — nothing to do.
            pass
        else:
            print(
                f"WARNING: {cosmos_patches_link} is a symlink but points to "
                f"'{current_target}' instead of '{patches_dir}'. "
                f"Skipping symlink update."
            )
    elif cosmos_patches_link.exists():
        # A real directory (or file) already exists — leave it alone.
        print(
            f"WARNING: {cosmos_patches_link} already exists as a non-symlink "
            f"directory/file. Skipping symlink creation."
        )
    else:
        cosmos_patches_link.symlink_to(patches_dir)
        print(f"SYMLINKED: {cosmos_patches_link} -> {patches_dir}")

    # ---- Step 8 — Summary logging --------------------------------------------
    print(f"\nTotal files patched: {total_patched}")
    print("All patches applied successfully.")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"ERROR: {exc}")
        sys.exit(1)
