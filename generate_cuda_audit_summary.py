#!/usr/bin/env python3
"""
Generate /workspace/Cosmos/audit/cuda_audit_summary.txt

Reads the 8 grep output files from /workspace/Cosmos/audit/ and the commit
info from _commit_info.txt, then produces a human-readable audit summary.
"""

import os
import glob

AUDIT_DIR = "/workspace/Cosmos/audit"
COSMOS_ROOT = "/workspace/Cosmos"
COMMIT_INFO_FILE = os.path.join(AUDIT_DIR, "_commit_info.txt")
OUTPUT_FILE = os.path.join(AUDIT_DIR, "cuda_audit_summary.txt")

# Categories that require detailed file:line listings
DETAIL_CATEGORIES = {"flash_attn", "apex", "te"}

# Mapping from category key → hits filename (known set of 8)
CATEGORY_FILES = {
    "flash_attn":         "flash_attn_hits.txt",
    "apex":               "apex_hits.txt",
    "te":                 "te_hits.txt",
    "cuda_direct":        "cuda_direct_hits.txt",
    "triton":             "triton_hits.txt",
    "cutlass":            "cutlass_hits.txt",
    "cudnn":              "cudnn_hits.txt",
    "tensorrt":           "tensorrt_hits.txt",
}

# Planner-flagged priority files (relative to COSMOS_ROOT)
PLANNER_FILES = [
    "cosmos1/models/autoregressive/modules/attention.py",
    "cosmos1/models/diffusion/module/attention.py",
    "cosmos1/models/diffusion/module/block.py",
    "cosmos1/models/common/norm.py",
    "cosmos1/utils/lazy_config.py",
    "cosmos1/models/autoregressive/model.py",
    "cosmos1/models/diffusion/model.py",
]


def read_commit_info(path: str) -> str:
    """Return the commit hash string from _commit_info.txt, or UNKNOWN."""
    try:
        with open(path, "r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if line:
                    return line
        return "UNKNOWN (file empty)"
    except FileNotFoundError:
        return "UNKNOWN (file not found)"
    except Exception as exc:
        return f"UNKNOWN ({exc})"


def read_hits_file(path: str):
    """
    Return a list of non-empty, stripped lines from a grep hits file.
    Returns an empty list gracefully if the file is missing or empty.
    """
    lines = []
    try:
        with open(path, "r", encoding="utf-8", errors="replace") as fh:
            for raw in fh:
                stripped = raw.strip()
                if stripped:
                    lines.append(stripped)
    except FileNotFoundError:
        pass  # empty result — file was never written (0 hits)
    except Exception as exc:
        lines.append(f"<error reading file: {exc}>")
    return lines


def extract_file_line(grep_line: str) -> str:
    """
    Extract the 'file:line_number' portion from a grep output line.

    grep -n output formats:
      filename:lineno:matched_content          (grep -rn)
      /absolute/path/to/file:lineno:content
    We want everything up to and including the second colon field (file:line).
    """
    # Split on ':' — first two fields are path and line number
    parts = grep_line.split(":")
    if len(parts) >= 2:
        # Reconstruct path (may contain colons on Windows-style paths, but
        # unlikely on Linux; take first two parts)
        file_part = parts[0].strip()
        lineno_part = parts[1].strip()
        if lineno_part.isdigit():
            return f"{file_part}:{lineno_part}"
    # Fallback: return the raw line trimmed to 120 chars
    return grep_line[:120]


def unique_file_lines(hits: list) -> list:
    """Return sorted, deduplicated file:line entries from raw grep lines."""
    seen = set()
    result = []
    for line in hits:
        fl = extract_file_line(line)
        if fl not in seen:
            seen.add(fl)
            result.append(fl)
    result.sort()
    return result


def check_planner_files(planner_paths: list, cosmos_root: str) -> list:
    """
    For each planner-flagged file, check existence and return
    list of (rel_path, status) tuples.
    """
    results = []
    for rel_path in planner_paths:
        abs_path = os.path.join(cosmos_root, rel_path)
        status = "EXISTS" if os.path.exists(abs_path) else "MISSING"
        results.append((rel_path, status))
    return results


def build_summary() -> str:
    lines = []

    def h1(title):
        lines.append("=" * 70)
        lines.append(title)
        lines.append("=" * 70)

    def h2(title):
        lines.append("")
        lines.append("-" * 60)
        lines.append(title)
        lines.append("-" * 60)

    # ── Header ──────────────────────────────────────────────────────────────
    h1("COSMOS CUDA DEPENDENCY AUDIT SUMMARY")
    lines.append("")

    # 1. Commit hash
    commit_hash = read_commit_info(COMMIT_INFO_FILE)
    lines.append(f"Cosmos Git Commit Hash : {commit_hash}")
    lines.append(f"Audit Directory        : {AUDIT_DIR}")
    lines.append(f"Report Generated       : cuda_audit_summary.txt")
    lines.append("")

    # ── 2. Per-category hit counts ───────────────────────────────────────────
    h2("SECTION 1 — Total Hit Counts per Category")
    lines.append("")

    category_hits = {}  # category_key → list of raw grep lines
    for category, filename in CATEGORY_FILES.items():
        filepath = os.path.join(AUDIT_DIR, filename)
        hits = read_hits_file(filepath)
        category_hits[category] = hits

    # Also auto-discover any extra *_hits.txt files not in our known set
    known_filenames = set(CATEGORY_FILES.values()) | {"_commit_info.txt", os.path.basename(OUTPUT_FILE)}
    for extra_path in sorted(glob.glob(os.path.join(AUDIT_DIR, "*_hits.txt"))):
        extra_filename = os.path.basename(extra_path)
        if extra_filename not in known_filenames:
            extra_key = extra_filename.replace("_hits.txt", "")
            hits = read_hits_file(extra_path)
            category_hits[extra_key] = hits

    col_w = max(len(k) for k in category_hits) + 2
    lines.append(f"  {'Category':<{col_w}}  {'File':<35}  Hits")
    lines.append(f"  {'-'*col_w}  {'-'*35}  ----")
    total_hits = 0
    for category, hits in category_hits.items():
        filename = CATEGORY_FILES.get(category, f"{category}_hits.txt")
        count = len(hits)
        total_hits += count
        lines.append(f"  {category:<{col_w}}  {filename:<35}  {count}")
    lines.append("")
    lines.append(f"  {'TOTAL':<{col_w}}  {'(all categories)':<35}  {total_hits}")
    lines.append("")

    # ── 3. Detailed file:line listings for flash_attn, apex, te ─────────────
    h2("SECTION 2 — Detailed file:line Listings (flash_attn, apex, transformer_engine)")

    detail_map = {
        "flash_attn": ("Flash Attention (flash_attn)", "flash_attn"),
        "apex":       ("NVIDIA Apex (apex)",           "apex"),
        "te":         ("Transformer Engine (te)",      "te"),
    }

    for key, (label, cat_key) in detail_map.items():
        lines.append("")
        lines.append(f"  [{label}]")
        hits = category_hits.get(cat_key, [])
        if not hits:
            lines.append("    (no hits found)")
        else:
            unique = unique_file_lines(hits)
            lines.append(f"    Unique file:line entries ({len(unique)} total):")
            for entry in unique:
                lines.append(f"      {entry}")

    lines.append("")

    # ── 4. Planner spec accuracy check ──────────────────────────────────────
    h2("SECTION 3 — Planner Spec Accuracy Check")
    lines.append("")
    lines.append("  Checking 7 planner-flagged priority files against")
    lines.append(f"  Cosmos root: {COSMOS_ROOT}")
    lines.append("")

    planner_results = check_planner_files(PLANNER_FILES, COSMOS_ROOT)
    exists_count = sum(1 for _, s in planner_results if s == "EXISTS")
    missing_count = sum(1 for _, s in planner_results if s == "MISSING")

    col_w2 = max(len(p) for p, _ in planner_results) + 2
    lines.append(f"  {'File Path':<{col_w2}}  Status")
    lines.append(f"  {'-'*col_w2}  ------")
    for rel_path, status in planner_results:
        lines.append(f"  {rel_path:<{col_w2}}  {status}")
    lines.append("")
    lines.append(f"  Summary: {exists_count}/{len(PLANNER_FILES)} planner files EXIST  |  "
                 f"{missing_count}/{len(PLANNER_FILES)} MISSING")
    lines.append("")

    # ── Footer ───────────────────────────────────────────────────────────────
    h1("END OF REPORT")
    lines.append("")

    return "\n".join(lines)


def main():
    summary = build_summary()

    # Ensure output directory exists
    os.makedirs(AUDIT_DIR, exist_ok=True)

    with open(OUTPUT_FILE, "w", encoding="utf-8") as fh:
        fh.write(summary)
        fh.write("\n")

    print(f"Summary written to: {OUTPUT_FILE}")
    print()
    # Also print to stdout so the caller can see results immediately
    print(summary)


if __name__ == "__main__":
    main()
