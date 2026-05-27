#!/usr/bin/env python3
"""generate_audit_notes.py

Reads deps/classification.json and produces deps/audit_notes.md — a
human-readable Markdown audit document describing every package's ROCm
porting status for the Cosmos 2.5 → AMD MI300X migration.

Sections generated
------------------
1. Header          – title, date placeholder, repo source.
2. Summary         – total packages audited, per-category counts.
3. Modified Packages – table of CUDA_ONLY / ROCM_REPLACE / SOURCE_BUILD
                       entries with Package, Original Version, Action, Rationale.
4. ROCm-Safe Packages – bulleted list of SAFE packages.
5. Source Build Required – detailed subsection per SOURCE_BUILD entry
                           with build instructions.
6. Notes & Caveats – general ROCm compatibility notes.

Environment variables
---------------------
DEPS_DIR
    Override the directory that contains classification.json and where
    audit_notes.md will be written.
    Defaults to ``<repo_root>/deps``.

Exit codes
----------
0  – success
1  – input file not found, unreadable, or has unexpected format / write error
"""

import json
import os
import sys
from datetime import date
from pathlib import Path

# ---------------------------------------------------------------------------
# Paths  (no hardcoded absolutes)
# ---------------------------------------------------------------------------
_REPO_ROOT = Path(__file__).resolve().parent.parent
_DEPS_DIR = Path(os.environ.get("DEPS_DIR", _REPO_ROOT / "deps"))

INPUT_FILE = _DEPS_DIR / "classification.json"
OUTPUT_FILE = _DEPS_DIR / "audit_notes.md"

# The canonical ordering used throughout the script.
_CATEGORIES = ("CUDA_ONLY", "ROCM_REPLACE", "SOURCE_BUILD", "SAFE")

# ---------------------------------------------------------------------------
# Human-readable labels / descriptions used in the document
# ---------------------------------------------------------------------------
_CATEGORY_LABELS = {
    "CUDA_ONLY":    "CUDA Only (drop)",
    "ROCM_REPLACE": "ROCm Replacement",
    "SOURCE_BUILD": "Source Build Required",
    "SAFE":         "ROCm-Safe (no change)",
}

_ACTION_LABELS = {
    "CUDA_ONLY":    "Drop – CUDA-specific, not applicable on ROCm",
    "ROCM_REPLACE": "Replace with ROCm-compatible wheel",
    "SOURCE_BUILD": "Source build from ROCm fork",
    "SAFE":         "Include as-is",
}

# Per-package source-build instructions keyed by canonical package name
# (lower-case, hyphen-normalised).  Provides a richer set of build steps
# than the brief description stored in the JSON.
_BUILD_INSTRUCTIONS: dict[str, list[str]] = {
    "flash-attn": [
        "Clone the ROCm flash-attention fork:",
        "```",
        "git clone https://github.com/ROCmSoftwarePlatform/flash-attention.git",
        "cd flash-attention",
        "git checkout rocm-main",
        "```",
        "Install build dependencies:",
        "```",
        "pip install ninja packaging",
        "```",
        "Build and install (GPU_ARCHS targets MI300X = gfx942):",
        "```",
        "GPU_ARCHS=gfx942 MAX_JOBS=4 pip install -e . --no-build-isolation",
        "```",
    ],
    "flash-attention": [
        "Same as **flash-attn** above — the two names refer to the same package.",
    ],
    "bitsandbytes": [
        "Clone the bitsandbytes-rocm branch:",
        "```",
        "git clone --branch rocm-main https://github.com/ROCmSoftwarePlatform/bitsandbytes.git",
        "cd bitsandbytes",
        "```",
        "Build for gfx942 (MI300X):",
        "```",
        "ROCM_TARGET_ARCH=gfx942 make hip",
        "pip install -e . --no-build-isolation",
        "```",
    ],
    "xformers": [
        "Clone the xformers ROCm fork:",
        "```",
        "git clone https://github.com/ROCmSoftwarePlatform/xformers.git",
        "cd xformers",
        "git submodule update --init --recursive",
        "```",
        "Build (ensure ROCm-enabled PyTorch is already installed):",
        "```",
        "PYTORCH_ROCM_ARCH=gfx942 pip install -e . --no-build-isolation",
        "```",
    ],
    "deepspeed": [
        "Install the ROCm-compatible DeepSpeed release from source:",
        "```",
        "git clone https://github.com/microsoft/DeepSpeed.git",
        "cd DeepSpeed",
        "```",
        "Build with ROCm ops enabled:",
        "```",
        "DS_BUILD_OPS=1 ROCM_ARCH=gfx942 pip install -e . --no-build-isolation",
        "```",
        "Verify ROCm ops loaded correctly:",
        "```",
        "python -c \"import deepspeed; deepspeed.ops.op_builder.AsyncIOBuilder().load()\"",
        "```",
    ],
}

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _normalise(name: str) -> str:
    import re
    return re.sub(r"[-_.]+", "-", name).strip().lower()


def _fmt_version(spec: str | None) -> str:
    """Return the version specifier string, or '(any)' when absent."""
    return spec if spec else "(any)"


def _md_escape_pipe(text: str) -> str:
    """Escape pipe characters so they don't break Markdown tables."""
    return text.replace("|", "\\|")


# ---------------------------------------------------------------------------
# Section builders  (each returns a list of Markdown lines)
# ---------------------------------------------------------------------------

def _build_header(today: str) -> list[str]:
    return [
        "# ROCm Dependency Audit — Cosmos 2.5",
        "",
        f"| Field | Value |",
        f"|-------|-------|",
        f"| **Date** | {today} |",
        f"| **Repo** | cosmos-predict2 (NVIDIA Cosmos 2.5) |",
        f"| **Target platform** | AMD Instinct MI300X (ROCm 6.x) |",
        f"| **Generated by** | `scripts/generate_audit_notes.py` |",
        f"| **Source data** | `deps/classification.json` |",
        "",
        "---",
        "",
    ]


def _build_summary(counts: dict[str, int], total: int) -> list[str]:
    lines = [
        "## Summary",
        "",
        f"**Total packages audited: {total}**",
        "",
        "| Category | Label | Count | % of total |",
        "|----------|-------|------:|-----------:|",
    ]
    for cat in _CATEGORIES:
        n = counts[cat]
        pct = f"{n / total * 100:.1f}" if total else "0.0"
        label = _CATEGORY_LABELS[cat]
        lines.append(f"| `{cat}` | {label} | {n} | {pct}% |")
    lines += ["", "---", ""]
    return lines


def _build_modified_packages(buckets: dict[str, list[dict]]) -> list[str]:
    """Table of every package that required a change."""
    modified_cats = ("CUDA_ONLY", "ROCM_REPLACE", "SOURCE_BUILD")
    lines = [
        "## Modified Packages",
        "",
        "The following packages required action (drop, replace, or source build) "
        "to support ROCm.",
        "",
        "| Package | Original Version | Action Taken | Rationale |",
        "|---------|-----------------|--------------|-----------|",
    ]

    for cat in modified_cats:
        for entry in buckets[cat]:
            pkg = _md_escape_pipe(entry["package"])
            ver = _md_escape_pipe(_fmt_version(entry.get("version_spec")))
            action = _md_escape_pipe(_ACTION_LABELS[cat])
            rationale = _md_escape_pipe(entry.get("reason", ""))
            repl = entry.get("rocm_replacement")
            if repl:
                rationale += f" → _{_md_escape_pipe(repl)}_"
            lines.append(f"| `{pkg}` | `{ver}` | {action} | {rationale} |")

    lines += ["", "---", ""]
    return lines


def _build_safe_packages(safe_entries: list[dict]) -> list[str]:
    lines = [
        "## ROCm-Safe Packages",
        "",
        "These packages have no known CUDA-specific dependency and can be "
        "installed as-is on a ROCm system.",
        "",
    ]
    if not safe_entries:
        lines.append("_(none)_")
    else:
        for entry in safe_entries:
            pkg = entry["package"]
            ver = _fmt_version(entry.get("version_spec"))
            lines.append(f"- `{pkg}` {ver}")
    lines += ["", "---", ""]
    return lines


def _build_source_build_section(source_entries: list[dict]) -> list[str]:
    lines = [
        "## Source Build Required",
        "",
        "The packages below have no drop-in ROCm binary wheel and must be "
        "compiled from a ROCm-enabled fork or branch.",
        "",
    ]

    if not source_entries:
        lines.append("_(none)_")
        lines += ["", "---", ""]
        return lines

    for entry in source_entries:
        pkg = entry["package"]
        ver = _fmt_version(entry.get("version_spec"))
        canon = _normalise(pkg)
        repl = entry.get("rocm_replacement") or "see project ROCm porting guide"

        lines += [
            f"### `{pkg}`",
            "",
            f"- **Original version spec:** `{ver}`",
            f"- **ROCm replacement:** {repl}",
            "",
            "**Build instructions:**",
            "",
        ]

        instructions = _BUILD_INSTRUCTIONS.get(canon)
        if instructions:
            lines.extend(instructions)
        else:
            lines += [
                "No detailed build instructions are available for this package.",
                "Consult the upstream ROCm porting documentation or the package's",
                "issue tracker for ROCm-specific guidance.",
            ]

        lines.append("")

    lines += ["---", ""]
    return lines


def _build_notes_and_caveats() -> list[str]:
    return [
        "## Notes & Caveats",
        "",
        "1. **ROCm version targeting** — Build instructions above target "
        "**ROCm 6.x** and GPU architecture **gfx942** (AMD Instinct MI300X). "
        "Adjust `ROCM_TARGET_ARCH` / `PYTORCH_ROCM_ARCH` / `GPU_ARCHS` flags "
        "if deploying on a different GPU family.",
        "",
        "2. **PyTorch wheel index** — ROCm-compatible PyTorch, torchvision, "
        "and torchaudio wheels are available from the official AMD index: "
        "`https://download.pytorch.org/whl/rocm6.1`. "
        "Always verify that the installed wheel matches your system ROCm version.",
        "",
        "3. **triton-rocm** — The ROCm port of Triton (`triton-rocm`) is a "
        "separate PyPI package. Do **not** install both `triton` and `triton-rocm` "
        "simultaneously; they conflict.",
        "",
        "4. **CUDA-only packages** — Packages classified as `CUDA_ONLY` "
        "(e.g. `nvidia-*`, `cuda-*`, `tensorrt`) must be removed from the "
        "environment entirely. Their presence does not cause import errors on "
        "ROCm but wastes disk space and can create confusing version conflicts.",
        "",
        "5. **Flash-attention performance** — The ROCm fork of flash-attention "
        "may not achieve identical performance to the CUDA version. Profile "
        "before and after migration and file issues against the ROCm fork if "
        "regressions are observed.",
        "",
        "6. **Source build reproducibility** — Pin the exact commit SHA of "
        "each ROCm fork used in your build environment for reproducibility. "
        "Record those SHAs in a companion `deps/build_manifest.json`.",
        "",
        "7. **This document is auto-generated** — Do not edit `audit_notes.md` "
        "by hand. Regenerate it by running `scripts/generate_audit_notes.py` "
        "after updating `deps/classification.json`.",
        "",
    ]


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    # -- Read classification.json ------------------------------------------
    if not INPUT_FILE.is_file():
        print(
            f"ERROR: {INPUT_FILE} not found.",
            file=sys.stderr,
        )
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
        print(
            "ERROR: classification.json must contain a JSON array.",
            file=sys.stderr,
        )
        sys.exit(1)

    # -- Categorise & count ------------------------------------------------
    counts: dict[str, int] = {c: 0 for c in _CATEGORIES}
    buckets: dict[str, list[dict]] = {c: [] for c in _CATEGORIES}

    for entry in entries:
        cat = entry.get("category", "SAFE")
        if cat not in counts:
            cat = "SAFE"
        counts[cat] += 1
        buckets[cat].append(entry)

    total = sum(counts.values())
    today = date.today().isoformat()

    # -- Assemble Markdown document ----------------------------------------
    md_lines: list[str] = []
    md_lines.extend(_build_header(today))
    md_lines.extend(_build_summary(counts, total))
    md_lines.extend(_build_modified_packages(buckets))
    md_lines.extend(_build_safe_packages(buckets["SAFE"]))
    md_lines.extend(_build_source_build_section(buckets["SOURCE_BUILD"]))
    md_lines.extend(_build_notes_and_caveats())

    # -- Write output file -------------------------------------------------
    try:
        OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)
        OUTPUT_FILE.write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    except OSError as exc:
        print(f"ERROR writing {OUTPUT_FILE}: {exc}", file=sys.stderr)
        sys.exit(1)

    print("audit_notes.md generated successfully")


if __name__ == "__main__":
    main()
