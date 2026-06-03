#!/usr/bin/env python3
"""
generate_audit_md.py
====================
Reads the grep output files and commit info from /workspace/Cosmos/audit/
and generates /workspace/Cosmos/audit/AUDIT_COMPLETE.md.

This script is intentionally limited to Step 4 of the audit pipeline: it only
reads existing files and writes one markdown document.  It does not clone,
grep, or require network access, so it can be re-run cheaply at any time.

Usage
-----
    python generate_audit_md.py

Expected inputs (all under /workspace/Cosmos/audit/):
    _commit_info.txt
    flash_attention_hits.txt
    apex_hits.txt
    transformer_engine_hits.txt
    xformers_hits.txt
    triton_hits.txt
    hardcoded_cuda_hits.txt
    cuda_torch_calls_hits.txt
    nccl_hits.txt

Output:
    /workspace/Cosmos/audit/AUDIT_COMPLETE.md
"""

import os
from collections import defaultdict
from datetime import date

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------

COSMOS_ROOT = "/workspace/Cosmos"
AUDIT_DIR = os.path.join(COSMOS_ROOT, "audit")

# ---------------------------------------------------------------------------
# Section definitions: (display heading, hits filename)
# The order here determines the order in the markdown.
# ---------------------------------------------------------------------------

SECTIONS = [
    ("Flash Attention",         "flash_attention_hits.txt"),
    ("Apex",                    "apex_hits.txt"),
    ("Transformer Engine",      "transformer_engine_hits.txt"),
    ("xformers",                "xformers_hits.txt"),
    ("Triton",                  "triton_hits.txt"),
    ("Hardcoded cuda device",   "hardcoded_cuda_hits.txt"),
    ("CUDA-specific torch calls", "cuda_torch_calls_hits.txt"),
    ("NCCL",                    "nccl_hits.txt"),
]

# Files the planner specification predicts will contain CUDA-specific code.
PLANNER_SPEC_FILES = [
    "cosmos1/models/autoregressive/modules/attention.py",
    "cosmos1/models/diffusion/module/attention.py",
    "cosmos1/models/diffusion/module/block.py",
    "cosmos1/models/common/norm.py",
    "cosmos1/utils/lazy_config.py",
    "cosmos1/models/autoregressive/model.py",
    "cosmos1/models/diffusion/model.py",
]

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def read_commit_hash() -> str:
    """Return the commit hash stored in _commit_info.txt, or 'unknown'."""
    path = os.path.join(AUDIT_DIR, "_commit_info.txt")
    try:
        with open(path, encoding="utf-8", errors="replace") as fh:
            for raw in fh:
                stripped = raw.strip()
                if stripped:
                    return stripped
    except FileNotFoundError:
        pass
    return "unknown"


def parse_hits(filename: str) -> dict:
    """
    Parse a grep output file (format: ``filepath:linenum:matched text``).

    Returns a dict mapping absolute filepath → hit count (number of matching
    lines).  Empty or missing files return an empty dict.

    Grep lines look like:
        /workspace/Cosmos/cosmos1/foo/bar.py:42:    import flash_attn
    We split on the first ':' to extract the filepath.  On Windows-style paths
    or unusual grep output the line might not contain a ':', in which case the
    whole line is treated as the filepath.
    """
    path = os.path.join(AUDIT_DIR, filename)
    hits: dict = defaultdict(int)
    try:
        with open(path, encoding="utf-8", errors="replace") as fh:
            for raw in fh:
                line = raw.rstrip("\n")
                if not line.strip():
                    continue
                colon_pos = line.find(":")
                if colon_pos == -1:
                    file_path = line.strip()
                else:
                    file_path = line[:colon_pos].strip()
                if file_path:
                    hits[file_path] += 1
    except FileNotFoundError:
        pass
    return dict(hits)


def format_section(heading: str, hits: dict) -> str:
    """Render one '## Heading hits: N files' section."""
    n = len(hits)
    lines = [f"## {heading} hits: {n} files"]
    for filepath in sorted(hits.keys()):
        count = hits[filepath]
        suffix = "hits" if count != 1 else "hit"
        lines.append(f"- `{filepath}` ({count} {suffix})")
    lines.append("")          # blank line after section
    return "\n".join(lines)


def format_planner_spec() -> str:
    """Render the '## Planner spec accuracy' section."""
    lines = ["## Planner spec accuracy"]
    for rel_path in PLANNER_SPEC_FILES:
        full_path = os.path.join(COSMOS_ROOT, rel_path)
        exists = os.path.isfile(full_path)
        checkbox = "[x]" if exists else "[ ]"
        status   = "EXISTS"  if exists else "MISSING"
        lines.append(f"- {checkbox} `{rel_path}` — {status}")
    lines.append("")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Main generation logic
# ---------------------------------------------------------------------------


def generate(audit_dir: str = AUDIT_DIR, cosmos_root: str = COSMOS_ROOT) -> str:
    """
    Generate AUDIT_COMPLETE.md and return its path.

    Parameters allow overriding paths for testing.
    """
    # Resolve globals if callers pass custom roots (handy for unit tests).
    global AUDIT_DIR, COSMOS_ROOT
    AUDIT_DIR   = audit_dir
    COSMOS_ROOT = cosmos_root

    os.makedirs(AUDIT_DIR, exist_ok=True)

    commit_hash = read_commit_hash()
    today       = date.today().strftime("%Y-%m-%d")

    md_parts = [
        "# Ground-Truth CUDA Audit",
        f"Cosmos commit: {commit_hash}",
        f"Date: {today}",
        "",
    ]

    for heading, filename in SECTIONS:
        hits = parse_hits(filename)
        md_parts.append(format_section(heading, hits))

    md_parts.append(format_planner_spec())

    content  = "\n".join(md_parts)
    out_path = os.path.join(AUDIT_DIR, "AUDIT_COMPLETE.md")

    with open(out_path, "w", encoding="utf-8") as fh:
        fh.write(content)

    # ------------------------------------------------------------------
    # Summary to stdout
    # ------------------------------------------------------------------
    print(f"[generate_audit_md] Written: {out_path}")
    print(f"  Cosmos commit : {commit_hash}")
    print(f"  Date          : {today}")
    for heading, filename in SECTIONS:
        hits = parse_hits(filename)
        print(f"  {heading:<30}: {len(hits)} files")

    return out_path


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    result = generate()
    print(f"\n[done] AUDIT_COMPLETE.md successfully generated at: {result}")
