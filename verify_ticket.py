#!/usr/bin/env python3
"""
Verification script for T013 ticket success criteria.
READ-ONLY: This script only reads and validates — it does NOT create or modify any files.
Exits with code 0 only if ALL checks pass, exit code 1 otherwise.
"""

import os
import re
import subprocess
import sys


AUDIT_DIR = "/workspace/Cosmos/audit"
COSMOS_DIR = "/workspace/Cosmos"
AUDIT_COMPLETE = os.path.join(AUDIT_DIR, "AUDIT_COMPLETE.md")
SUMMARY_FILE = os.path.join(AUDIT_DIR, "cuda_audit_summary.txt")

GREP_FILES = [
    "flash_attn_hits.txt",
    "apex_hits.txt",
    "te_hits.txt",
    "xformers_hits.txt",
    "triton_hits.txt",
    "cuda_device_hits.txt",
    "cuda_specific_hits.txt",
    "nccl_hits.txt",
]

# Track overall pass/fail
all_passed = True


def report(label: str, passed: bool, detail: str = "") -> None:
    global all_passed
    status = "PASS" if passed else "FAIL"
    if not passed:
        all_passed = False
    suffix = f" — {detail}" if detail else ""
    print(f"[{status}] {label}{suffix}")


# ---------------------------------------------------------------------------
# Check 1: /workspace/Cosmos exists and is a git repo
# ---------------------------------------------------------------------------
cosmos_exists = os.path.isdir(COSMOS_DIR)
report(
    "Check 1: /workspace/Cosmos directory exists",
    cosmos_exists,
    "" if cosmos_exists else f"{COSMOS_DIR} is not a directory",
)

if cosmos_exists:
    try:
        result = subprocess.run(
            ["git", "-C", COSMOS_DIR, "rev-parse", "--is-inside-work-tree"],
            capture_output=True,
            text=True,
        )
        is_git = result.returncode == 0 and result.stdout.strip() == "true"
        report(
            "Check 1b: /workspace/Cosmos is a git repository",
            is_git,
            "" if is_git else (result.stderr.strip() or "not a git repo"),
        )
    except FileNotFoundError:
        report("Check 1b: /workspace/Cosmos is a git repository", False, "git command not found")
else:
    report("Check 1b: /workspace/Cosmos is a git repository", False, "directory does not exist, skipping git check")

# ---------------------------------------------------------------------------
# Check 2: AUDIT_COMPLETE.md exists and is non-empty
# ---------------------------------------------------------------------------
audit_complete_exists = os.path.isfile(AUDIT_COMPLETE)
if audit_complete_exists:
    audit_complete_size = os.path.getsize(AUDIT_COMPLETE)
    non_empty = audit_complete_size > 0
    report(
        "Check 2: AUDIT_COMPLETE.md exists and is non-empty",
        non_empty,
        f"{audit_complete_size} bytes" if non_empty else "file is empty (0 bytes)",
    )
else:
    report("Check 2: AUDIT_COMPLETE.md exists and is non-empty", False, f"{AUDIT_COMPLETE} not found")

# ---------------------------------------------------------------------------
# Check 3: AUDIT_COMPLETE.md contains "Cosmos commit:" + 40-char hex hash
# ---------------------------------------------------------------------------
COMMIT_PATTERN = re.compile(r"^Cosmos commit:\s*([0-9a-f]{40})\s*$", re.MULTILINE | re.IGNORECASE)
PLACEHOLDER_PATTERN = re.compile(r"^Cosmos commit:\s*<[^>]+>", re.MULTILINE)

if audit_complete_exists and non_empty:
    try:
        with open(AUDIT_COMPLETE, "r", encoding="utf-8", errors="replace") as fh:
            content = fh.read()
        match = COMMIT_PATTERN.search(content)
        placeholder = PLACEHOLDER_PATTERN.search(content)
        if match and not placeholder:
            report(
                "Check 3: AUDIT_COMPLETE.md contains valid 'Cosmos commit:' hash",
                True,
                f"hash={match.group(1)}",
            )
        elif placeholder:
            report(
                "Check 3: AUDIT_COMPLETE.md contains valid 'Cosmos commit:' hash",
                False,
                f"line contains a placeholder: '{placeholder.group(0).strip()}'",
            )
        else:
            report(
                "Check 3: AUDIT_COMPLETE.md contains valid 'Cosmos commit:' hash",
                False,
                "no line matching 'Cosmos commit: <40-char-hex>' found",
            )
    except OSError as exc:
        report("Check 3: AUDIT_COMPLETE.md contains valid 'Cosmos commit:' hash", False, str(exc))
else:
    report(
        "Check 3: AUDIT_COMPLETE.md contains valid 'Cosmos commit:' hash",
        False,
        "skipped — file missing or empty",
    )

# ---------------------------------------------------------------------------
# Check 4: All 8 grep output files exist
# ---------------------------------------------------------------------------
for fname in GREP_FILES:
    fpath = os.path.join(AUDIT_DIR, fname)
    exists = os.path.isfile(fpath)
    report(
        f"Check 4: {fname} exists",
        exists,
        "" if exists else f"{fpath} not found",
    )

# ---------------------------------------------------------------------------
# Check 5: flash_attn_hits.txt and apex_hits.txt are valid (entries OR 0 bytes)
#          — NOT placeholder text
# ---------------------------------------------------------------------------
FILE_LINE_PATTERN = re.compile(r"^[^:]+:\d+")  # file:line format

PLACEHOLDER_TEXTS = [
    re.compile(r"<", re.IGNORECASE),
    re.compile(r"placeholder", re.IGNORECASE),
    re.compile(r"no results", re.IGNORECASE),
    re.compile(r"TODO", re.IGNORECASE),
]

for fname in ("flash_attn_hits.txt", "apex_hits.txt"):
    fpath = os.path.join(AUDIT_DIR, fname)
    if not os.path.isfile(fpath):
        report(
            f"Check 5: {fname} is valid (entries or explicitly empty)",
            False,
            "file not found",
        )
        continue

    size = os.path.getsize(fpath)
    if size == 0:
        # Explicitly empty — acceptable
        report(
            f"Check 5: {fname} is valid (entries or explicitly empty)",
            True,
            "file is explicitly empty (0 bytes) — acceptable",
        )
        continue

    # Non-empty: must contain real file:line entries, not placeholder text
    try:
        with open(fpath, "r", encoding="utf-8", errors="replace") as fh:
            lines = fh.readlines()

        has_placeholder = any(
            pat.search(line) for line in lines for pat in PLACEHOLDER_TEXTS
        )
        has_entries = any(FILE_LINE_PATTERN.match(line.strip()) for line in lines)

        if has_placeholder:
            report(
                f"Check 5: {fname} is valid (entries or explicitly empty)",
                False,
                "file contains placeholder text",
            )
        elif has_entries:
            report(
                f"Check 5: {fname} is valid (entries or explicitly empty)",
                True,
                f"{sum(1 for l in lines if FILE_LINE_PATTERN.match(l.strip()))} file:line entries found",
            )
        else:
            # Non-empty but no recognisable entries and no placeholder — borderline;
            # surface it as a failure so a human can inspect
            report(
                f"Check 5: {fname} is valid (entries or explicitly empty)",
                False,
                f"non-empty ({size} bytes) but no 'file:line' entries detected — inspect manually",
            )
    except OSError as exc:
        report(
            f"Check 5: {fname} is valid (entries or explicitly empty)",
            False,
            str(exc),
        )

# ---------------------------------------------------------------------------
# Check 6: cuda_audit_summary.txt exists
# ---------------------------------------------------------------------------
summary_exists = os.path.isfile(SUMMARY_FILE)
report(
    "Check 6: cuda_audit_summary.txt exists",
    summary_exists,
    "" if summary_exists else f"{SUMMARY_FILE} not found",
)

# ---------------------------------------------------------------------------
# Final result
# ---------------------------------------------------------------------------
print()
if all_passed:
    print("=" * 60)
    print("ALL CHECKS PASSED")
    print("=" * 60)
    sys.exit(0)
else:
    print("=" * 60)
    print("ONE OR MORE CHECKS FAILED — see FAIL lines above")
    print("=" * 60)
    sys.exit(1)
