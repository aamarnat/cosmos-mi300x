#!/usr/bin/env python3
"""
Generate /workspace/Cosmos/audit/AUDIT_COMPLETE.md from grep output files
and commit info in /workspace/Cosmos/audit/.
"""

import os
from collections import defaultdict
from datetime import date

AUDIT_DIR = "/workspace/Cosmos/audit"

# Ordered list of (section_heading, filename_stem) pairs
SECTIONS = [
    ("Flash Attention", "flash_attention_hits.txt"),
    ("Apex", "apex_hits.txt"),
    ("Transformer Engine", "transformer_engine_hits.txt"),
    ("xformers", "xformers_hits.txt"),
    ("Triton", "triton_hits.txt"),
    ("Hardcoded cuda device", "hardcoded_cuda_hits.txt"),
    ("CUDA-specific torch calls", "cuda_torch_calls_hits.txt"),
    ("NCCL", "nccl_hits.txt"),
]

# Files the planner spec says should exist in the Cosmos repo
PLANNER_SPEC_FILES = [
    "cosmos1/models/autoregressive/modules/attention.py",
    "cosmos1/models/diffusion/module/attention.py",
    "cosmos1/models/diffusion/module/block.py",
    "cosmos1/models/common/norm.py",
    "cosmos1/utils/lazy_config.py",
    "cosmos1/models/autoregressive/model.py",
    "cosmos1/models/diffusion/model.py",
]

COSMOS_ROOT = "/workspace/Cosmos"


def read_commit_info() -> str:
    """Read the commit hash from _commit_info.txt."""
    path = os.path.join(AUDIT_DIR, "_commit_info.txt")
    try:
        with open(path, "r") as f:
            content = f.read().strip()
        # Accept first non-empty line that looks like a hash or description
        for line in content.splitlines():
            line = line.strip()
            if line:
                return line
        return "unknown"
    except FileNotFoundError:
        return "unknown"


def parse_hits_file(filename: str) -> dict:
    """
    Parse a grep-output hits file.

    Each line is expected to be:
        path/to/file.py:  <match content>
    or just:
        path/to/file.py:<match content>

    Returns a dict mapping filepath -> hit_count (number of matching lines).
    """
    path = os.path.join(AUDIT_DIR, filename)
    hits: dict = defaultdict(int)
    try:
        with open(path, "r", errors="replace") as f:
            for line in f:
                line = line.rstrip("\n")
                if not line.strip():
                    continue
                # The file path is everything before the first ':'
                colon_idx = line.find(":")
                if colon_idx == -1:
                    # No colon — treat whole line as a filename with 1 hit
                    hits[line.strip()] += 1
                else:
                    filepath = line[:colon_idx].strip()
                    if filepath:
                        hits[filepath] += 1
    except FileNotFoundError:
        pass  # Return empty dict — file doesn't exist yet
    return dict(hits)


def format_section(heading: str, hits: dict) -> str:
    """Format one audit section as Markdown."""
    n = len(hits)
    lines = [f"## {heading} hits: {n} files"]
    if hits:
        # Sort by filepath for deterministic output
        for filepath in sorted(hits.keys()):
            count = hits[filepath]
            lines.append(f"- `{filepath}` ({count} hit{'s' if count != 1 else ''})")
    lines.append("")  # blank line after section
    return "\n".join(lines)


def check_planner_spec() -> list:
    """
    Check whether each file in PLANNER_SPEC_FILES exists inside COSMOS_ROOT.
    Returns list of formatted markdown list items.
    """
    items = []
    for rel_path in PLANNER_SPEC_FILES:
        full_path = os.path.join(COSMOS_ROOT, rel_path)
        exists = os.path.isfile(full_path)
        checkbox = "[x]" if exists else "[ ]"
        status = "EXISTS" if exists else "MISSING"
        items.append(f"- {checkbox} `{rel_path}` — {status}")
    return items


def main():
    commit_hash = read_commit_info()
    today = date.today().strftime("%Y-%m-%d")

    md_lines = [
        "# Ground-Truth CUDA Audit",
        f"Cosmos commit: {commit_hash}",
        f"Date: {today}",
        "",
    ]

    for heading, filename in SECTIONS:
        hits = parse_hits_file(filename)
        md_lines.append(format_section(heading, hits))

    # Planner spec accuracy section
    md_lines.append("## Planner spec accuracy")
    spec_items = check_planner_spec()
    md_lines.extend(spec_items)
    md_lines.append("")  # trailing newline

    output = "\n".join(md_lines)

    out_path = os.path.join(AUDIT_DIR, "AUDIT_COMPLETE.md")
    os.makedirs(AUDIT_DIR, exist_ok=True)
    with open(out_path, "w") as f:
        f.write(output)

    print(f"Written: {out_path}")
    print(f"Commit:  {commit_hash}")
    print(f"Date:    {today}")
    print()
    # Quick summary
    for heading, filename in SECTIONS:
        hits = parse_hits_file(filename)
        print(f"  {heading}: {len(hits)} files")


if __name__ == "__main__":
    main()
