#!/usr/bin/env python3
"""
End-to-end audit script:
1. Clone NVIDIA/Cosmos (skip if already present)
2. Record commit info to /workspace/Cosmos/audit/_commit_info.txt
3. Run the 8 grep searches and write *_hits.txt files
4. Generate /workspace/Cosmos/audit/AUDIT_COMPLETE.md

Designed to be idempotent: safe to re-run.
"""

import os
import re
import subprocess
import sys
from collections import defaultdict
from datetime import date

REPO_URL = "https://github.com/NVIDIA/Cosmos.git"
COSMOS_ROOT = "/workspace/Cosmos"
AUDIT_DIR = os.path.join(COSMOS_ROOT, "audit")

# (section_heading, output_filename, grep_pattern)
# -r  = recursive, -l  = listing files only (we want lines so NO -l)
# We capture each matching line so we can count hits per file.
GREP_SPECS = [
    (
        "Flash Attention",
        "flash_attention_hits.txt",
        r"flash.?attn|flash_attention|FlashAttention",
    ),
    (
        "Apex",
        "apex_hits.txt",
        r"\bapex\b",
    ),
    (
        "Transformer Engine",
        "transformer_engine_hits.txt",
        r"transformer.?engine|TransformerEngine",
    ),
    (
        "xformers",
        "xformers_hits.txt",
        r"\bxformers\b",
    ),
    (
        "Triton",
        "triton_hits.txt",
        r"\btriton\b",
    ),
    (
        "Hardcoded cuda device",
        "hardcoded_cuda_hits.txt",
        r"['\"]cuda(?::\d+)?['\"]|\.to\(['\"]cuda",
    ),
    (
        "CUDA-specific torch calls",
        "cuda_torch_calls_hits.txt",
        r"torch\.cuda\.|\.cuda\(\)|cuda\(\)|\.pin_memory\(\)|torch\.backends\.cuda",
    ),
    (
        "NCCL",
        "nccl_hits.txt",
        r"\bnccl\b",
    ),
]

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
# Step 1 – Clone
# ---------------------------------------------------------------------------

def clone_repo():
    git_dir = os.path.join(COSMOS_ROOT, ".git")
    if os.path.isdir(git_dir):
        print(f"[clone] Repository already present at {COSMOS_ROOT} — skipping.")
        return
    print(f"[clone] Cloning {REPO_URL} → {COSMOS_ROOT} …")
    subprocess.run(
        ["git", "clone", "--depth=1", REPO_URL, COSMOS_ROOT],
        check=True,
    )
    print("[clone] Done.")


# ---------------------------------------------------------------------------
# Step 2 – Commit info
# ---------------------------------------------------------------------------

def write_commit_info():
    os.makedirs(AUDIT_DIR, exist_ok=True)
    out_path = os.path.join(AUDIT_DIR, "_commit_info.txt")
    print(f"[commit] Writing commit info → {out_path}")
    result = subprocess.run(
        ["git", "-C", COSMOS_ROOT, "rev-parse", "HEAD"],
        check=True,
        capture_output=True,
        text=True,
    )
    commit_hash = result.stdout.strip()
    with open(out_path, "w") as f:
        f.write(commit_hash + "\n")
    print(f"[commit] HEAD = {commit_hash}")
    return commit_hash


# ---------------------------------------------------------------------------
# Step 3 – Grep
# ---------------------------------------------------------------------------

def run_greps():
    os.makedirs(AUDIT_DIR, exist_ok=True)
    for heading, filename, pattern in GREP_SPECS:
        out_path = os.path.join(AUDIT_DIR, filename)
        print(f"[grep] {heading} → {filename}")
        # grep -rn: recursive + line numbers; -E: extended regex; -I: skip binary
        # --include: only Python files (most of Cosmos logic is Python)
        result = subprocess.run(
            [
                "grep",
                "-rn",
                "-E",
                "-I",
                "--include=*.py",
                pattern,
                COSMOS_ROOT,
            ],
            capture_output=True,
            text=True,
            errors="replace",
        )
        with open(out_path, "w") as f:
            f.write(result.stdout)
        line_count = result.stdout.count("\n")
        print(f"         {line_count} matching lines")


# ---------------------------------------------------------------------------
# Step 4 – Parse & generate AUDIT_COMPLETE.md
# ---------------------------------------------------------------------------

def read_commit_info_file() -> str:
    path = os.path.join(AUDIT_DIR, "_commit_info.txt")
    try:
        with open(path) as f:
            for line in f:
                line = line.strip()
                if line:
                    return line
    except FileNotFoundError:
        pass
    return "unknown"


def parse_hits_file(filename: str) -> dict:
    path = os.path.join(AUDIT_DIR, filename)
    hits: dict = defaultdict(int)
    try:
        with open(path, errors="replace") as f:
            for line in f:
                line = line.rstrip("\n")
                if not line.strip():
                    continue
                colon_idx = line.find(":")
                if colon_idx == -1:
                    hits[line.strip()] += 1
                else:
                    filepath = line[:colon_idx].strip()
                    if filepath:
                        hits[filepath] += 1
    except FileNotFoundError:
        pass
    return dict(hits)


def format_section(heading: str, hits: dict) -> str:
    n = len(hits)
    lines = [f"## {heading} hits: {n} files"]
    for filepath in sorted(hits.keys()):
        count = hits[filepath]
        lines.append(f"- `{filepath}` ({count} hit{'s' if count != 1 else ''})")
    lines.append("")
    return "\n".join(lines)


def check_planner_spec() -> list:
    items = []
    for rel_path in PLANNER_SPEC_FILES:
        full_path = os.path.join(COSMOS_ROOT, rel_path)
        exists = os.path.isfile(full_path)
        checkbox = "[x]" if exists else "[ ]"
        status = "EXISTS" if exists else "MISSING"
        items.append(f"- {checkbox} `{rel_path}` — {status}")
    return items


def generate_markdown():
    commit_hash = read_commit_info_file()
    today = date.today().strftime("%Y-%m-%d")

    md_lines = [
        "# Ground-Truth CUDA Audit",
        f"Cosmos commit: {commit_hash}",
        f"Date: {today}",
        "",
    ]

    for heading, filename, _ in GREP_SPECS:
        hits = parse_hits_file(filename)
        md_lines.append(format_section(heading, hits))

    md_lines.append("## Planner spec accuracy")
    md_lines.extend(check_planner_spec())
    md_lines.append("")

    output = "\n".join(md_lines)

    out_path = os.path.join(AUDIT_DIR, "AUDIT_COMPLETE.md")
    with open(out_path, "w") as f:
        f.write(output)

    print(f"\n[md] Written: {out_path}")
    print(f"     Commit:  {commit_hash}")
    print(f"     Date:    {today}")
    print()
    for heading, filename, _ in GREP_SPECS:
        hits = parse_hits_file(filename)
        print(f"     {heading}: {len(hits)} files")

    return out_path


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    clone_repo()
    write_commit_info()
    run_greps()
    generate_markdown()
    print("\n[done] AUDIT_COMPLETE.md successfully generated.")


if __name__ == "__main__":
    main()
