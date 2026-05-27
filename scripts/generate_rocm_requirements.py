#!/usr/bin/env python3
"""generate_rocm_requirements.py

Reads deps/classification.json and generates deps/requirements_rocm.txt —
a valid pip requirements file patched for ROCm, suitable for installing
Cosmos 2.5 dependencies on an AMD GPU system.

Category handling
-----------------
SAFE          Included as-is with original version specifiers.
CUDA_ONLY     Commented out with an explanatory skip note.
ROCM_REPLACE  Replaced with the ROCm-compatible equivalent package/index.
SOURCE_BUILD  Retained with a # BUILD: <instructions> comment explaining
              the required custom build step.

Environment variables
---------------------
DEPS_DIR
    Override the directory that contains classification.json and where
    requirements_rocm.txt will be written.
    Defaults to ``<repo_root>/deps``.

Exit codes
----------
0  – success
1  – input file not found or unreadable / write error
"""
import json
import os
import sys
from pathlib import Path

# ---------------------------------------------------------------------------
# Paths  (no hardcoded absolutes)
# ---------------------------------------------------------------------------
_REPO_ROOT = Path(__file__).resolve().parent.parent
_DEPS_DIR = Path(os.environ.get("DEPS_DIR", _REPO_ROOT / "deps"))

INPUT_FILE = _DEPS_DIR / "classification.json"
OUTPUT_FILE = _DEPS_DIR / "requirements_rocm.txt"

# ---------------------------------------------------------------------------
# ROCm wheel index
# ---------------------------------------------------------------------------
# Official AMD / ROCm PyTorch wheel index for ROCm 6.x (update as needed).
ROCM_TORCH_INDEX_URL = "https://download.pytorch.org/whl/rocm6.1"

# Package name → ROCm pip name (used only for ROCM_REPLACE entries).
# The rocm_replacement field in the JSON already carries the human-readable
# description; these entries drive the *actual* pip token written to the file.
_ROCM_PACKAGE_MAP = {
    "torch":        "torch",           # satisfied by ROCm index wheel
    "torchvision":  "torchvision",     # satisfied by ROCm index wheel
    "torchaudio":   "torchaudio",      # satisfied by ROCm index wheel
    "triton":       "triton-rocm",     # ROCm-specific triton package
}

# Packages whose versions should NOT be carried over to the ROCm replacement
# (the ROCm index provides a pinned compatible build; adding the original
# specifier would likely exclude it).
_DROP_VERSION_ON_REPLACE = frozenset({"torch", "torchvision", "torchaudio", "triton"})


def _normalise(name: str) -> str:
    import re
    return re.sub(r"[-_.]+", "-", name).strip().lower()


# ---------------------------------------------------------------------------
# Line renderers  (each returns a list of strings to add to the file)
# ---------------------------------------------------------------------------

def _render_safe(entry: dict) -> list[str]:
    """Emit the package exactly as-is."""
    name = entry["package"]
    spec = entry["version_spec"] or ""
    return [f"{name}{spec}"]


def _render_cuda_only(entry: dict) -> list[str]:
    """Comment out CUDA-only packages with a clear skip annotation."""
    name = entry["package"]
    spec = entry["version_spec"] or ""
    reason = entry.get("reason", "CUDA-only")

    # Decide on a human-readable skip label.
    if "specific" in reason.lower() or "cuda" in reason.lower():
        label = "CUDA-only, not needed on ROCm"
    else:
        label = "replaced by shim"

    return [f"# SKIP - {label}  # {name}{spec}"]


def _render_rocm_replace(entry: dict) -> list[str]:
    """Swap in the ROCm-compatible package name."""
    canon = _normalise(entry["package"])
    rocm_pkg = _ROCM_PACKAGE_MAP.get(canon)

    if rocm_pkg is None:
        # Fallback: emit a commented line with a TODO so nothing breaks silently.
        name = entry["package"]
        spec = entry["version_spec"] or ""
        repl = entry.get("rocm_replacement") or "unknown"
        return [f"# TODO: ROCM_REPLACE - manual substitution needed  # {name}{spec}  -> {repl}"]

    # Decide whether to carry the original version specifier.
    if canon in _DROP_VERSION_ON_REPLACE:
        spec = ""
        note = f"  # ROCm wheel from {ROCM_TORCH_INDEX_URL}"
    else:
        spec = entry["version_spec"] or ""
        note = f"  # ROCm replacement for {entry['package']}"

    return [f"{rocm_pkg}{spec}{note}"]


def _render_source_build(entry: dict) -> list[str]:
    """Include the package with a BUILD comment detailing the custom build."""
    name = entry["package"]
    spec = entry["version_spec"] or ""
    instructions = entry.get("rocm_replacement") or "see project ROCm porting guide"
    return [
        f"# BUILD: {instructions}",
        f"{name}{spec}",
    ]


# ---------------------------------------------------------------------------
# Header / footer helpers
# ---------------------------------------------------------------------------

def _build_header(counts: dict, total: int) -> list[str]:
    from datetime import date
    today = date.today().isoformat()
    lines = [
        "# =============================================================================",
        "# requirements_rocm.txt",
        "# ROCm-patched dependency file for Cosmos 2.5",
        "# =============================================================================",
        "#",
        "# This file was generated automatically by scripts/generate_rocm_requirements.py",
        f"# Source data : deps/classification.json",
        f"# Generated   : {today}",
        "#",
        "# Category legend:",
        "#   SAFE         – included as-is; no CUDA-specific dependency",
        "#   CUDA_ONLY    – commented out (CUDA-specific, not applicable on ROCm)",
        "#   ROCM_REPLACE – swapped for ROCm-compatible package / wheel",
        "#   SOURCE_BUILD – kept with a BUILD comment explaining the custom step",
        "#",
        f"# Totals: {total} packages | "
        + " | ".join(f"{k}: {v}" for k, v in sorted(counts.items())),
        "#",
        "# =============================================================================",
        "",
        "# ---------------------------------------------------------------------------",
        "# ROCm PyTorch wheel index (covers torch, torchvision, torchaudio)",
        "# ---------------------------------------------------------------------------",
        f"--extra-index-url {ROCM_TORCH_INDEX_URL}",
        "",
    ]
    return lines


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    # -- Read classification.json -------------------------------------------
    if not INPUT_FILE.is_file():
        print(f"ERROR: {INPUT_FILE} not found.", file=sys.stderr)
        print(
            "       Run scripts/classify_deps.py first to generate it.",
            file=sys.stderr,
        )
        sys.exit(1)

    try:
        entries = json.loads(INPUT_FILE.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        print(f"ERROR reading {INPUT_FILE}: {exc}", file=sys.stderr)
        sys.exit(1)

    if not isinstance(entries, list):
        print("ERROR: classification.json must contain a JSON array.", file=sys.stderr)
        sys.exit(1)

    # -- Categorise & count ------------------------------------------------
    categories = ("CUDA_ONLY", "ROCM_REPLACE", "SOURCE_BUILD", "SAFE")
    counts: dict[str, int] = {c: 0 for c in categories}
    buckets: dict[str, list[dict]] = {c: [] for c in categories}

    for entry in entries:
        cat = entry.get("category", "SAFE")
        if cat not in counts:
            cat = "SAFE"
        counts[cat] += 1
        buckets[cat].append(entry)

    total = sum(counts.values())

    # -- Build output lines ------------------------------------------------
    renderers = {
        "SAFE":         _render_safe,
        "CUDA_ONLY":    _render_cuda_only,
        "ROCM_REPLACE": _render_rocm_replace,
        "SOURCE_BUILD": _render_source_build,
    }

    section_titles = {
        "SAFE":         "SAFE — architecture-agnostic packages",
        "CUDA_ONLY":    "CUDA_ONLY — commented out (not applicable on ROCm)",
        "ROCM_REPLACE": "ROCM_REPLACE — swapped for ROCm-compatible equivalents",
        "SOURCE_BUILD": "SOURCE_BUILD — custom build required",
    }

    out_lines = _build_header(counts, total)

    for cat in categories:
        pkgs = buckets[cat]
        title = section_titles[cat]
        separator = "# " + "-" * 75
        out_lines += [
            separator,
            f"# {title}  ({counts[cat]} package{'s' if counts[cat] != 1 else ''})",
            separator,
        ]
        if not pkgs:
            out_lines.append("# (none)")
        else:
            for entry in pkgs:
                out_lines.extend(renderers[cat](entry))
        out_lines.append("")   # blank line between sections

    # -- Write output file -------------------------------------------------
    try:
        OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)
        OUTPUT_FILE.write_text("\n".join(out_lines) + "\n", encoding="utf-8")
    except OSError as exc:
        print(f"ERROR writing {OUTPUT_FILE}: {exc}", file=sys.stderr)
        sys.exit(1)

    # -- Print summary to stdout -------------------------------------------
    width = 55
    print("=" * width)
    print("  ROCm Requirements Generator")
    print("=" * width)
    print(f"  Input : {INPUT_FILE}")
    print(f"  Output: {OUTPUT_FILE}")
    print(f"  Total : {total}")
    print("-" * width)
    for cat in categories:
        c = counts[cat]
        pct = f"{c / total * 100:.1f}" if total else "0.0"
        print(f"  {cat:<15} {c:>3}  ({pct:>5}%)")
    print("=" * width)


if __name__ == "__main__":
    main()
