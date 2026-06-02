#!/usr/bin/env python3
"""
validate_md_report.py
Validates cosmos_benchmark_results.md for completeness and real measured data.
Prints OK/FAIL prefix for each check and exits 1 on the first failure.
"""

import os
import re
import sys

REPORT_PATH = os.path.join(os.path.dirname(__file__), "cosmos_benchmark_results.md")

# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────

def ok(msg: str) -> None:
    print(f"OK   {msg}")


def fail(msg: str) -> None:
    print(f"FAIL {msg}", file=sys.stderr)
    sys.exit(1)


def check(condition: bool, ok_msg: str, fail_msg: str) -> None:
    if condition:
        ok(ok_msg)
    else:
        fail(fail_msg)


# ─────────────────────────────────────────────────────────────────────────────
# CHECK 1 — File exists and is non-empty
# ─────────────────────────────────────────────────────────────────────────────

exists = os.path.isfile(REPORT_PATH)
check(
    exists,
    f"File exists: {REPORT_PATH}",
    f"File not found: {REPORT_PATH}",
)

size = os.path.getsize(REPORT_PATH)
check(
    size > 0,
    f"File is non-empty ({size} bytes)",
    f"File is empty (0 bytes): {REPORT_PATH}",
)

# Load content for all subsequent checks
with open(REPORT_PATH, "r", encoding="utf-8") as fh:
    content = fh.read()

lines = content.splitlines()

# ─────────────────────────────────────────────────────────────────────────────
# CHECK 2 — No placeholder patterns; no degenerate 0.0 / 0.00 timing values
# ─────────────────────────────────────────────────────────────────────────────

PLACEHOLDER_PATTERNS = [
    (r'\bTODO\b',        "literal 'TODO'"),
    (r'\bN/A\b',         "literal 'N/A'"),
    (r'\bplaceholder\b', "literal 'placeholder' (lowercase)"),
    (r'\bPLACEHOLDER\b', "literal 'PLACEHOLDER' (uppercase)"),
    (r'\bTBD\b',         "literal 'TBD'"),
    # A standalone 0.0 or 0.00 that looks like a timing cell value:
    # match table cells: | 0.0 | or | 0.00 |
    (r'\|\s*0\.0{1,2}\s*\|', "degenerate timing value '0.0' or '0.00' in a table cell"),
]

for pattern, description in PLACEHOLDER_PATTERNS:
    match = re.search(pattern, content)
    check(
        match is None,
        f"No placeholder pattern found ({description})",
        f"Placeholder pattern detected — {description} — at position {match.start() if match else '?'}: "
        f"'{match.group() if match else ''}'. Remove all placeholder values before publishing.",
    )

# ─────────────────────────────────────────────────────────────────────────────
# CHECK 3 — Required sections present (case-insensitive heading search)
# ─────────────────────────────────────────────────────────────────────────────

REQUIRED_SECTIONS = {
    "System Info":            r'#+\s+system\s+info',
    "BF16":                   r'#+.*\bbf16\b',
    "FP16":                   r'#+.*\bfp16\b',
    "Comparison (or Table)":  r'#+.*\bcomparison\b',
}

for label, pattern in REQUIRED_SECTIONS.items():
    found = re.search(pattern, content, re.IGNORECASE)
    check(
        found is not None,
        f"Section heading found: '{label}'",
        f"Required section heading NOT found: '{label}' "
        f"(searched for pattern: {pattern!r}). Add a '## {label}' heading.",
    )

# ─────────────────────────────────────────────────────────────────────────────
# CHECK 4 — GPU model name present
# ─────────────────────────────────────────────────────────────────────────────

gpu_found = re.search(r'MI300X|Instinct', content)
check(
    gpu_found is not None,
    f"GPU model name found ('{gpu_found.group()}' at pos {gpu_found.start()})" if gpu_found else "",
    "GPU model name NOT found — expected 'MI300X' or 'Instinct' somewhere in the report.",
)

# ─────────────────────────────────────────────────────────────────────────────
# CHECK 5 — Per-step denoising times: steps 1 through 35 must be listed
# ─────────────────────────────────────────────────────────────────────────────

# We need Step 1 … Step 35.  Steps appear as table rows like:  |  1 |  or  | Step 1 |
# Strategy: collect all integer step indices found in the document, then verify coverage.

# Match patterns: "| 1 |" style rows or "Step 1" style labels.
step_indices_found: set[int] = set()

# Pattern A: table row where first cell is a bare integer (step index column)
for m in re.finditer(r'\|\s*(\d+)\s*\|', content):
    step_indices_found.add(int(m.group(1)))

# Pattern B: explicit "Step N" or "step N" label
for m in re.finditer(r'\bstep\s+(\d+)\b', content, re.IGNORECASE):
    step_indices_found.add(int(m.group(1)))

required_steps = set(range(1, 36))  # 1 … 35 inclusive
missing_steps = required_steps - step_indices_found

check(
    len(missing_steps) == 0,
    f"All per-step entries Step 1 … Step 35 are present "
    f"(found indices: {sorted(step_indices_found & required_steps)})",
    f"Missing per-step entries for step(s): {sorted(missing_steps)}. "
    f"The report must list timing for every denoising step 1 through 35.",
)

# ─────────────────────────────────────────────────────────────────────────────
# CHECK 6 — Total inference time reported for BOTH BF16 and FP16
# ─────────────────────────────────────────────────────────────────────────────

# Split content into BF16 and FP16 sections by locating their headings.
# We look for headings that contain 'BF16' and 'FP16' and take the text that
# follows each until the next same-or-higher-level heading.

def extract_section(text: str, section_pattern: str) -> str:
    """Return text from the first heading matching section_pattern to the next heading."""
    heading_re = re.compile(r'^(#+)\s+', re.MULTILINE)
    section_re = re.compile(section_pattern, re.IGNORECASE)

    heading_matches = list(heading_re.finditer(text))
    for i, hm in enumerate(heading_matches):
        line_end = text.find('\n', hm.start())
        heading_line = text[hm.start(): line_end if line_end != -1 else len(text)]
        if section_re.search(heading_line):
            start = hm.start()
            # End = start of next heading at same or shallower depth, or EOF
            level = len(hm.group(1))
            end = len(text)
            for jm in heading_matches[i + 1:]:
                if len(jm.group(1)) <= level:
                    end = jm.start()
                    break
            return text[start:end]
    return ""


bf16_section = extract_section(content, r'\bbf16\b')
fp16_section = extract_section(content, r'\bfp16\b')

# Pattern: a line containing 'total' (case-insensitive) with a numeric seconds value nearby.
TOTAL_TIME_RE = re.compile(
    r'total[^\n]*\b(\d+\.?\d*)\b|\b(\d+\.?\d*)\b[^\n]*total',
    re.IGNORECASE,
)

bf16_total = TOTAL_TIME_RE.search(bf16_section)
check(
    bf16_total is not None and bf16_section != "",
    f"Total inference time found in BF16 section "
    f"(value near 'total': '{bf16_total.group().strip()[:60] if bf16_total else '?'}')",
    "Total inference time NOT found in BF16 section. "
    "Add a row/line with 'total' and a numeric seconds value under the BF16 heading.",
)

fp16_total = TOTAL_TIME_RE.search(fp16_section)
check(
    fp16_total is not None and fp16_section != "",
    f"Total inference time found in FP16 section "
    f"(value near 'total': '{fp16_total.group().strip()[:60] if fp16_total else '?'}')",
    "Total inference time NOT found in FP16 section. "
    "Add a row/line with 'total' and a numeric seconds value under the FP16 heading.",
)

# ─────────────────────────────────────────────────────────────────────────────
# CHECK 7 — Peak VRAM reported in GB
#
# The report uses two styles:
#   a) Inline:  "56.55 GB"                    → number immediately before 'GB'
#   b) Table:   "| Peak VRAM (GB) | 56.55 |"  → 'GB' and number on same line
# We accept either form.
# ─────────────────────────────────────────────────────────────────────────────

# Style (a): number immediately followed by GB (e.g. "56.55 GB")
VRAM_INLINE_RE = re.compile(r'\b(\d+\.?\d*)\s*GB\b', re.IGNORECASE)

# Style (b): a line that contains 'GB' *and* a decimal/integer value anywhere
#            on the same line (e.g. "| Peak VRAM (GB) | 56.55 |")
VRAM_LINE_RE = re.compile(
    r'^[^\n]*\bGB\b[^\n]*\b(\d+\.\d+)\b|^[^\n]*\b(\d+\.\d+)\b[^\n]*\bGB\b',
    re.IGNORECASE | re.MULTILINE,
)

vram_inline  = VRAM_INLINE_RE.findall(content)
vram_on_line = [m[0] or m[1] for m in VRAM_LINE_RE.findall(content)]

vram_values = vram_inline or vram_on_line
check(
    bool(vram_values),
    f"Peak VRAM reported in GB — found value(s): {vram_values}",
    "Peak VRAM in GB NOT found. "
    "Add a line/row containing a numeric value and 'GB' "
    "(e.g., '56.55 GB' or '| Peak VRAM (GB) | 56.55 |').",
)

# ─────────────────────────────────────────────────────────────────────────────
# All checks passed
# ─────────────────────────────────────────────────────────────────────────────
print()
print("All checks passed. cosmos_benchmark_results.md is valid.")
sys.exit(0)
