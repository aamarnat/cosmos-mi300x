#!/usr/bin/env bash
# validate_report.sh — Validates cosmos_benchmark_results.md for required content.
# Usage: ./validate_report.sh [path/to/cosmos_benchmark_results.md]
# Exit 0 on full pass, exit 1 on first failure (with a specific error message).

set -euo pipefail

# ── Resolve report path ────────────────────────────────────────────────────────
REPORT="${1:-cosmos_benchmark_results.md}"

# ── Helper: fail with a labelled message and exit 1 ──────────────────────────
fail() {
    echo "REPORT VALIDATION FAILED — $*" >&2
    exit 1
}

# ── Helper: extract the line range for a named section ───────────────────────
# Usage: section_lines <file> <start_pattern> <stop_pattern>
# Prints just the lines belonging to that section (exclusive of stop line).
section_lines() {
    local file="$1" start="$2" stop="$3"
    awk "/$start/{found=1; next} found && /$stop/{exit} found{print}" "$file"
}

echo "Validating: $REPORT"
echo "──────────────────────────────────────────────────────────────────────────"

# ══════════════════════════════════════════════════════════════════════════════
# CHECK 1 — File exists and is non-zero size
# ══════════════════════════════════════════════════════════════════════════════
[ -f "$REPORT" ]    || fail "CHECK 1 FAILED — file '$REPORT' does not exist"
[ -s "$REPORT" ]    || fail "CHECK 1 FAILED — file '$REPORT' is empty (zero bytes)"
echo "[PASS] CHECK 1  — File exists and is non-zero size"

# ══════════════════════════════════════════════════════════════════════════════
# CHECK 2 — GPU device name mentions MI300X or gfx942
# We look on the GPU name row specifically (the table row whose first cell says
# "GPU name" or "GPU device" or similar).  Falling back to a full-file scan is
# acceptable too, but anchoring to the GPU-name row prevents the hostname
# (e.g. "mi300x-node") from giving a false positive.
# Strategy: find any line that contains "GPU" AND also contains MI300X/gfx942.
# ══════════════════════════════════════════════════════════════════════════════
grep -iP "gpu" "$REPORT" | grep -qiE "(MI300X|gfx942)" \
    || fail "CHECK 2 FAILED — no GPU-name row containing 'MI300X' or 'gfx942' found"
echo "[PASS] CHECK 2  — GPU device name (MI300X / gfx942) present"

# ══════════════════════════════════════════════════════════════════════════════
# CHECK 3 — ROCm version string present
# Strategy: find a line that contains "ROCm" (case-insensitive) AND a version
# number (N.N…) anywhere on that same line.  Pipe-filtering avoids the
# fixed-width \D{0,N} quantifier problem caused by table-cell padding.
# ══════════════════════════════════════════════════════════════════════════════
grep -iP "rocm" "$REPORT" | grep -qP "[0-9]+\.[0-9]" \
    || fail "CHECK 3 FAILED — no ROCm version string found (expected: a line with 'ROCm' and a version number N.N…)"
echo "[PASS] CHECK 3  — ROCm version string present"

# ══════════════════════════════════════════════════════════════════════════════
# CHECK 4 — PyTorch version string present
# Same two-step strategy: find a line with "PyTorch" that also has N.N…
# ══════════════════════════════════════════════════════════════════════════════
grep -iP "pytorch" "$REPORT" | grep -qP "[0-9]+\.[0-9]" \
    || fail "CHECK 4 FAILED — no PyTorch version string found (expected: a line with 'PyTorch' and a version number N.N…)"
echo "[PASS] CHECK 4  — PyTorch version string present"

# ══════════════════════════════════════════════════════════════════════════════
# CHECK 5 — Python version string present
# Exclude "PyTorch" lines so that the PyTorch row alone cannot satisfy this.
# ══════════════════════════════════════════════════════════════════════════════
grep -iP "python" "$REPORT" | grep -viP "pytorch" | grep -qP "[0-9]+\.[0-9]" \
    || fail "CHECK 5 FAILED — no Python version string found (expected: a line with 'Python' and a version number N.N…)"
echo "[PASS] CHECK 5  — Python version string present"

# ══════════════════════════════════════════════════════════════════════════════
# Helper: extract lines from a named ## section up to the next ## section.
# We do this with awk so we don't need ERE backreferences.
# ══════════════════════════════════════════════════════════════════════════════
get_section() {
    # $1 = file, $2 = section heading (exact text after "## ")
    local file="$1" heading="$2"
    awk -v h="## ${heading}" '
        $0 == h        { inside=1; next }
        inside && /^## / { exit }
        inside           { print }
    ' "$file"
}

# ══════════════════════════════════════════════════════════════════════════════
# Shared logic — validate one run section (BF16 or FP16)
# ══════════════════════════════════════════════════════════════════════════════
validate_run_section() {
    local label="$1"     # "BF16" or "FP16"
    local check_base="$2" # 6 or 7
    local section

    section="$(get_section "$REPORT" "${label} Run")"

    [ -n "$section" ] \
        || fail "CHECK ${check_base} FAILED — '## ${label} Run' section not found in report"

    # ── CHECK Nx.a — Total inference time exists and is a positive float ──────
    local infer_line infer_val
    infer_line="$(echo "$section" | grep -iP "Total inference time" | head -1)" \
        || true
    [ -n "$infer_line" ] \
        || fail "CHECK ${check_base} FAILED [${label}] — 'Total inference time' row not found in ${label} section"

    # Extract the numeric value from the table cell (e.g. "| 210.500 s |")
    infer_val="$(echo "$infer_line" | grep -oP '[0-9]+\.[0-9]+'  | head -1)" || true
    [ -n "$infer_val" ] \
        || fail "CHECK ${check_base} FAILED [${label}] — could not parse a numeric value from 'Total inference time' row"

    # Must not be exactly 0.0 (awk does float comparison)
    awk -v v="$infer_val" 'BEGIN { if (v+0 <= 0) exit 1; exit 0 }' \
        || fail "CHECK ${check_base} FAILED [${label}] — Total inference time is zero or negative: '$infer_val'"
    echo "[PASS] CHECK ${check_base}a — ${label} Total inference time is a positive float ($infer_val s)"

    # ── CHECK Nx.b — Per-step table has exactly 35 data rows ─────────────────
    # Data rows: lines starting with | followed by spaces then a digit (step number).
    # This intentionally skips the header row (| Step | …) and separator (|---|…).
    local step_rows
    step_rows="$(echo "$section" \
        | grep -cP "^\|\s+[0-9]+\s+\|")" || true
    [ "$step_rows" -eq 35 ] \
        || fail "CHECK ${check_base} FAILED [${label}] — expected 35 per-step data rows, found ${step_rows}"
    echo "[PASS] CHECK ${check_base}b — ${label} per-step table has exactly 35 data rows"

    # ── CHECK Nx.c — Peak VRAM reported ──────────────────────────────────────
    echo "$section" | grep -qiP "Peak VRAM" \
        || fail "CHECK 8 FAILED [${label}] — 'Peak VRAM' not found in ${label} section"
    echo "[PASS] CHECK 8${label:0:1} — ${label} peak VRAM usage reported"
}

# ══════════════════════════════════════════════════════════════════════════════
# CHECK 6 — BF16 section
# ══════════════════════════════════════════════════════════════════════════════
validate_run_section "BF16" "6"

# ══════════════════════════════════════════════════════════════════════════════
# CHECK 7 — FP16 section
# ══════════════════════════════════════════════════════════════════════════════
validate_run_section "FP16" "7"

# (Peak VRAM checks for both sections are done inside validate_run_section above.)

# ══════════════════════════════════════════════════════════════════════════════
# CHECK 9 — Side-by-side comparison table exists
# ══════════════════════════════════════════════════════════════════════════════
# The comparison section must contain a markdown table with both BF16 and FP16
# columns — detected by finding a table row that contains both tokens.
COMPARISON_SECTION="$(get_section "$REPORT" "BF16 vs FP16 Comparison")"
[ -n "$COMPARISON_SECTION" ] \
    || fail "CHECK 9 FAILED — '## BF16 vs FP16 Comparison' section not found"

# The header row should reference both precisions.
echo "$COMPARISON_SECTION" | grep -qiP "BF16" \
    || fail "CHECK 9 FAILED — comparison table does not reference BF16"
echo "$COMPARISON_SECTION" | grep -qiP "FP16" \
    || fail "CHECK 9 FAILED — comparison table does not reference FP16"

# Must have at least one data row (pipe-delimited, non-separator line with digits).
local_cmp_rows="$(echo "$COMPARISON_SECTION" | grep -cP "^\|[^|]+\|[^-|]" || true)"
[ "$local_cmp_rows" -ge 1 ] \
    || fail "CHECK 9 FAILED — comparison table has no data rows"
echo "[PASS] CHECK 9  — Side-by-side BF16 vs FP16 comparison table present"

# ══════════════════════════════════════════════════════════════════════════════
# CHECK 10 — No timing field contains 'N/A', 'placeholder', or exactly '0.0'
# We scan ALL table rows in the file (lines containing '|') for these patterns.
# ══════════════════════════════════════════════════════════════════════════════

# N/A (case-insensitive)
bad_na="$(grep -niP "^\|.*\bN/A\b" "$REPORT" | head -5 || true)"
[ -z "$bad_na" ] \
    || fail "CHECK 10 FAILED — 'N/A' found in timing field(s):
$bad_na"

# placeholder (case-insensitive)
bad_ph="$(grep -niP "^\|.*\bplaceholder\b" "$REPORT" | head -5 || true)"
[ -z "$bad_ph" ] \
    || fail "CHECK 10 FAILED — 'placeholder' found in timing field(s):
$bad_ph"

# Exactly 0.0 as a timing value — match "| 0.0 " or "| 0.0s" patterns in table cells.
# We look for a cell that is only the value 0.0 (with optional surrounding spaces/units),
# avoiding false positives on legitimate values like 0.012, 40.0, etc.
bad_zero="$(grep -niP "^\|[^|]*\|\s*0\.0\s*(s\s*)?\|" "$REPORT" | head -5 || true)"
[ -z "$bad_zero" ] \
    || fail "CHECK 10 FAILED — exact '0.0' found as a timing value in table field(s):
$bad_zero"

echo "[PASS] CHECK 10 — No 'N/A', 'placeholder', or exact '0.0' in any timing field"

# ══════════════════════════════════════════════════════════════════════════════
# ALL CHECKS PASSED
# ══════════════════════════════════════════════════════════════════════════════
echo "──────────────────────────────────────────────────────────────────────────"
echo "REPORT VALIDATION PASSED"
exit 0
