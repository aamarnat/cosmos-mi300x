#!/usr/bin/env python3
"""
Generate /workspace/Cosmos/audit/cuda_audit_summary.txt

Reads the 8 grep output files from /workspace/Cosmos/audit/ and the commit
info from _commit_info.txt, then produces a human-readable audit summary.

Sections:
  1. Cosmos git commit hash
  2. Total count of hits per category (all 8 files)
  3. Detailed unique file:line entries for flash_attn, apex, transformer_engine
  4. Planner spec accuracy check (7 priority files — EXISTS/MISSING)
"""

import os

AUDIT_DIR = "/workspace/Cosmos/audit"
COSMOS_ROOT = "/workspace/Cosmos"
COMMIT_INFO_FILE = os.path.join(AUDIT_DIR, "_commit_info.txt")
OUTPUT_FILE = os.path.join(AUDIT_DIR, "cuda_audit_summary.txt")

# The 8 grep output files and their display labels (in report order)
CATEGORY_FILES = [
    ("flash_attn",      "flash_attn_hits.txt"),
    ("apex",            "apex_hits.txt"),
    ("transformer_engine (te)", "te_hits.txt"),
    ("cuda_specific",   "cuda_specific_hits.txt"),
    ("cuda_device",     "cuda_device_hits.txt"),
    ("triton",          "triton_hits.txt"),
    ("nccl",            "nccl_hits.txt"),
    ("xformers",        "xformers_hits.txt"),
]

# Categories that get detailed file:line listings
DETAIL_CATEGORIES = {
    "flash_attn":               "flash_attn_hits.txt",
    "apex":                     "apex_hits.txt",
    "transformer_engine (te)":  "te_hits.txt",
}

# 7 planner-flagged priority files (relative to COSMOS_ROOT)
PLANNER_FILES = [
    "cosmos1/models/autoregressive/modules/attention.py",
    "cosmos1/models/diffusion/module/attention.py",
    "cosmos1/models/diffusion/module/block.py",
    "cosmos1/models/common/norm.py",
    "cosmos1/utils/lazy_config.py",
    "cosmos1/models/autoregressive/model.py",
    "cosmos1/models/diffusion/model.py",
]


def read_commit_hash(path):
    """
    Read _commit_info.txt and extract the full commit hash.
    The last non-blank line is expected to be the full 40-char SHA.
    Falls back to the first non-blank line if no 40-char hex is found.
    """
    try:
        with open(path, "r", encoding="utf-8") as fh:
            lines = [l.strip() for l in fh if l.strip()]
    except FileNotFoundError:
        return "UNKNOWN (file not found)"
    except Exception as exc:
        return f"UNKNOWN ({exc})"

    if not lines:
        return "UNKNOWN (file empty)"

    # Look for a 40-character hex string (full SHA)
    for line in reversed(lines):
        if len(line) == 40 and all(c in "0123456789abcdefABCDEF" for c in line):
            return line

    # Fallback: return first line
    return lines[0]


def read_hits(path):
    """
    Return list of non-empty stripped lines from a grep hits file.
    Handles missing/empty files gracefully (returns []).
    """
    try:
        with open(path, "r", encoding="utf-8", errors="replace") as fh:
            return [l.strip() for l in fh if l.strip()]
    except FileNotFoundError:
        return []
    except Exception:
        return []


def extract_file_line(grep_line):
    """
    Extract 'file:line_number' from a grep -rn output line.
    Format: filepath:lineno:content
    """
    parts = grep_line.split(":")
    if len(parts) >= 2 and parts[1].strip().isdigit():
        return f"{parts[0].strip()}:{parts[1].strip()}"
    # Fallback
    return grep_line[:200]


def unique_file_lines(hits):
    """Return sorted, deduplicated file:line entries."""
    seen = set()
    result = []
    for line in hits:
        fl = extract_file_line(line)
        if fl not in seen:
            seen.add(fl)
            result.append(fl)
    result.sort()
    return result


def main():
    out = []

    def section(title):
        out.append("")
        out.append("=" * 72)
        out.append(title)
        out.append("=" * 72)

    # ── Header ──────────────────────────────────────────────────────────
    section("COSMOS CUDA DEPENDENCY AUDIT SUMMARY")
    out.append("")

    # 1. Commit hash
    commit_hash = read_commit_hash(COMMIT_INFO_FILE)
    out.append(f"Cosmos Git Commit Hash: {commit_hash}")
    out.append(f"Audit Directory       : {AUDIT_DIR}")
    out.append("")

    # ── 2. Per-category hit counts ──────────────────────────────────────
    section("SECTION 1 — Total Hit Counts per Category")
    out.append("")

    # Read all category files
    all_hits = {}  # category_label → list of lines
    for label, filename in CATEGORY_FILES:
        filepath = os.path.join(AUDIT_DIR, filename)
        hits = read_hits(filepath)
        all_hits[label] = hits

    label_w = max(len(label) for label, _ in CATEGORY_FILES) + 2
    fname_w = max(len(fn) for _, fn in CATEGORY_FILES) + 2

    out.append(f"  {'Category':<{label_w}}  {'File':<{fname_w}}  Hits")
    out.append(f"  {'-' * label_w}  {'-' * fname_w}  ----")

    total = 0
    for label, filename in CATEGORY_FILES:
        count = len(all_hits[label])
        total += count
        out.append(f"  {label:<{label_w}}  {filename:<{fname_w}}  {count}")

    out.append(f"  {'':<{label_w}}  {'':<{fname_w}}  ----")
    out.append(f"  {'TOTAL':<{label_w}}  {'':<{fname_w}}  {total}")
    out.append("")

    # ── 3. Detailed file:line listings ──────────────────────────────────
    section("SECTION 2 — Detailed file:line Listings")
    out.append("")

    for detail_label, detail_file in DETAIL_CATEGORIES.items():
        out.append(f"  [{detail_label}]")
        hits = all_hits.get(detail_label, [])
        if not hits:
            out.append("    (0 hits — no entries)")
        else:
            unique = unique_file_lines(hits)
            out.append(f"    Unique file:line entries: {len(unique)}")
            for entry in unique:
                out.append(f"      {entry}")
        out.append("")

    # ── 4. Planner spec accuracy check ──────────────────────────────────
    section("SECTION 3 — Planner Spec Accuracy Check")
    out.append("")
    out.append(f"  Checking {len(PLANNER_FILES)} planner-flagged priority files")
    out.append(f"  against Cosmos root: {COSMOS_ROOT}")
    out.append("")

    path_w = max(len(p) for p in PLANNER_FILES) + 2

    out.append(f"  {'File Path':<{path_w}}  Status")
    out.append(f"  {'-' * path_w}  -------")

    exists_count = 0
    for rel_path in PLANNER_FILES:
        abs_path = os.path.join(COSMOS_ROOT, rel_path)
        if os.path.exists(abs_path):
            status = "EXISTS"
            exists_count += 1
        else:
            status = "MISSING"
        out.append(f"  {rel_path:<{path_w}}  {status}")

    missing_count = len(PLANNER_FILES) - exists_count
    out.append("")
    out.append(f"  Result: {exists_count}/{len(PLANNER_FILES)} EXISTS, "
               f"{missing_count}/{len(PLANNER_FILES)} MISSING")
    out.append("")

    # ── Footer ──────────────────────────────────────────────────────────
    out.append("=" * 72)
    out.append("END OF REPORT")
    out.append("=" * 72)
    out.append("")

    summary = "\n".join(out)

    # Write output
    os.makedirs(AUDIT_DIR, exist_ok=True)
    with open(OUTPUT_FILE, "w", encoding="utf-8") as fh:
        fh.write(summary)

    print(f"Summary written to: {OUTPUT_FILE}")
    print()
    print(summary)


if __name__ == "__main__":
    main()
