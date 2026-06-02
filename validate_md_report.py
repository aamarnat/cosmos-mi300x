#!/usr/bin/env python3
"""Validate cosmos_benchmark_results.md for completeness and real data."""

import os
import re
import sys

REPORT_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                           "cosmos_benchmark_results.md")


def fail(msg: str) -> None:
    print(f"FAIL: {msg}", file=sys.stderr)
    sys.exit(1)


def ok(msg: str) -> None:
    print(f"OK: {msg}")


# ── Check 1: File exists and is non-empty ────────────────────────────────────
if not os.path.isfile(REPORT_PATH):
    fail(f"File does not exist: {REPORT_PATH}")

file_size = os.path.getsize(REPORT_PATH)
if file_size == 0:
    fail("File exists but is empty (zero bytes)")

with open(REPORT_PATH, "r", encoding="utf-8") as fh:
    content = fh.read()

if not content.strip():
    fail("File exists but contains only whitespace")

ok(f"File exists and is non-empty ({file_size} bytes)")

# ── Check 2: No placeholder / fake timing values ─────────────────────────────
placeholder_patterns = [
    (r'\bTODO\b',        "found 'TODO'"),
    (r'\bN/A\b',         "found 'N/A'"),
    (r'\bplaceholder\b', "found 'placeholder'"),
    (r'\bPLACEHOLDER\b', "found 'PLACEHOLDER'"),
    (r'\bTBD\b',         "found 'TBD'"),
]

for pattern, desc in placeholder_patterns:
    if re.search(pattern, content):
        fail(f"Placeholder detected — {desc}")

# Check for timing values that are exactly 0.0 or 0.00 (suspicious zeros)
# Match table cells like "| 0.0 |" or "| 0.00 |" but NOT values like "0.01"
# or "0.0143" which are legitimate small measurements.
zero_pattern = r'\|\s*0\.0+\s*\|'
matches = re.findall(zero_pattern, content)
if matches:
    fail(f"Suspicious zero timing value(s) found: {matches}")

ok("No placeholder patterns or suspicious zero timing values detected")

# ── Check 3: Required sections exist ─────────────────────────────────────────
content_lower = content.lower()

required_sections = {
    "System Info":   r'system\s*info',
    "BF16":          r'bf16',
    "FP16":          r'fp16',
    "Comparison":    r'comparison(?:\s+table)?',
}

for label, pattern in required_sections.items():
    if not re.search(pattern, content_lower):
        fail(f"Required section missing: '{label}'")

ok("All required sections found (System Info, BF16, FP16, Comparison)")

# ── Check 4: GPU model name present ──────────────────────────────────────────
if "MI300X" not in content and "Instinct" not in content:
    fail("GPU model name not found — expected 'MI300X' or 'Instinct'")

ok("GPU model name found (MI300X / Instinct)")

# ── Check 5: Per-step denoising times (step 1 .. step 35) ────────────────────
missing_steps = []
for step_num in range(1, 36):
    # Match step references in a table row like "| 1 |" or text like "step 1"
    # The markdown uses "Step Index" column with numeric values.
    pattern = rf'(?:step\s+{step_num}\b|\|\s*{step_num}\s*\|)'
    if not re.search(pattern, content, re.IGNORECASE):
        missing_steps.append(step_num)

if missing_steps:
    fail(f"Missing per-step denoising times for step(s): {missing_steps}")

ok("Per-step denoising times found for steps 1 through 35")

# ── Check 6: Total inference time reported for BOTH BF16 and FP16 ────────────
# Split content into BF16 and FP16 sections and check each has a "total" near
# a numeric seconds value.

# Find section boundaries using headings
bf16_match = re.search(r'(?:^|\n)#+\s*.*BF16', content, re.IGNORECASE)
fp16_match = re.search(r'(?:^|\n)#+\s*.*FP16', content, re.IGNORECASE)

if not bf16_match:
    fail("Cannot locate BF16 section heading")
if not fp16_match:
    fail("Cannot locate FP16 section heading")

# Determine section text — BF16 section goes from its heading to the FP16
# heading (or to end). FP16 section goes from its heading to end.
sections_sorted = sorted(
    [("BF16", bf16_match.start()), ("FP16", fp16_match.start())],
    key=lambda x: x[1],
)

# Build section slices
section_texts = {}
for i, (name, start) in enumerate(sections_sorted):
    if i + 1 < len(sections_sorted):
        end = sections_sorted[i + 1][1]
    else:
        end = len(content)
    section_texts[name] = content[start:end]

# Pattern: a line/cell containing 'total' AND a numeric seconds value nearby
total_time_pattern = re.compile(
    r'total.*?\d+\.\d+', re.IGNORECASE | re.DOTALL
)

for precision in ("BF16", "FP16"):
    section = section_texts.get(precision, "")
    if not total_time_pattern.search(section):
        fail(f"Total inference time not found in {precision} section")

ok("Total inference time reported for both BF16 and FP16")

# ── Check 7: Peak VRAM reported in GB ────────────────────────────────────────
# Accept either "<number> GB" directly (e.g. "56.55 GB"), or a table row
# whose label contains "GB" alongside a numeric value in the next cell
# (e.g. "| Peak VRAM (GB) | 56.55 |").
vram_direct = re.compile(r'\d+(?:\.\d+)?\s*GB', re.IGNORECASE)
vram_table_row = re.compile(
    r'^\|[^|]*GB[^|]*\|[^|]*\d+(?:\.\d+)?[^|]*\|',
    re.IGNORECASE | re.MULTILINE,
)
if not vram_direct.search(content) and not vram_table_row.search(content):
    fail("Peak VRAM in GB not found (expected pattern: <number> GB "
         "or a table row with GB label and numeric value)")

ok("Peak VRAM reported in GB")

# ── All checks passed ────────────────────────────────────────────────────────
print("\n✅ All validation checks passed.")
