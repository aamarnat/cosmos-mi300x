#!/usr/bin/env bash
# validate_report.sh — Validates cosmos_benchmark_results.md for required content.
#
# Checks performed:
#   1.  File exists and is non-zero size.
#   2.  GPU device name mentions 'MI300X' or 'gfx942'.
#   3.  ROCm version string present (e.g. "ROCm 6.1.0").
#   4.  PyTorch version string present.
#   5.  Python version string present.
#   6.  BF16 section: positive total inference time + exactly 35 per-step data rows.
#   7.  FP16 section: positive total inference time + exactly 35 per-step data rows.
#   8.  Peak VRAM usage reported for both BF16 and FP16 runs.
#   9.  Side-by-side comparison table exists with BF16 and FP16 columns.
#  10.  No timing field contains 'N/A', 'placeholder', or exactly '0.0'.
#
# Usage:
#   ./validate_report.sh [path/to/cosmos_benchmark_results.md]
#
# Exits 0 on success ("REPORT VALIDATION PASSED"), exits 1 on first failure
# with a clear message naming the specific check that failed.

set -euo pipefail

###############################################################################
# Configuration
###############################################################################
REPORT="${1:-cosmos_benchmark_results.md}"

###############################################################################
# Helper: print a failure message to stderr and exit 1
###############################################################################
fail() {
    echo "VALIDATION FAILED — $*" >&2
    exit 1
}

###############################################################################
# Helper: extract the body of a "## <heading>" section (up to next "## " or EOF)
# Usage: get_section <file> <heading_text>
#   e.g. get_section report.md "BF16 Run"
###############################################################################
get_section() {
    local file="$1" heading="$2"
    awk -v h="## ${heading}" '
        $0 == h          { inside = 1; next }
        inside && /^## / { exit }
        inside           { print }
    ' "$file"
}

###############################################################################
# Helper: validate a single precision-run section (used for checks 6/7 + 8)
#
# Verifies:
#   a) Section heading "## <LABEL> Run" exists and is non-empty.
#   b) Total inference time row exists and contains a positive float (not 0.0).
#   c) Per-step denoising table has exactly 35 data rows (excluding header/sep).
#   d) Peak VRAM usage is mentioned somewhere in the section.
###############################################################################
validate_run_section() {
    local label="$1"       # "BF16" or "FP16"
    local check_num="$2"   # "6" or "7"

    # -- Extract the section body -----------------------------------------------
    local section
    section="$(get_section "$REPORT" "${label} Run")"
    [ -n "$section" ] \
        || fail "CHECK ${check_num}: '## ${label} Run' section not found in report"

    # -- Total inference time: must be a positive float, not 0.0 ----------------
    local infer_line infer_val
    infer_line="$(echo "$section" | grep -i 'Total inference time' | head -1)" || true
    [ -n "$infer_line" ] \
        || fail "CHECK ${check_num}: [${label}] 'Total inference time' row not found"

    # Grab the first decimal number on that line (e.g. "210.500" from "| 210.500 s |")
    infer_val="$(echo "$infer_line" | grep -oE '[0-9]+\.[0-9]+' | head -1)" || true
    [ -n "$infer_val" ] \
        || fail "CHECK ${check_num}: [${label}] could not parse a numeric value from Total inference time row"

    # Reject zero or negative via awk float comparison
    awk -v v="$infer_val" 'BEGIN { if (v + 0 <= 0) exit 1; exit 0 }' \
        || fail "CHECK ${check_num}: [${label}] Total inference time is zero or negative (${infer_val})"
    echo "[PASS] CHECK ${check_num}a — ${label} total inference time is a positive float (${infer_val} s)"

    # -- Per-step table: exactly 35 data rows -----------------------------------
    # A data row starts with "|", optional whitespace, then a digit (step number),
    # which excludes the header ("| Step | …") and separator ("|---|…") rows.
    local step_rows
    step_rows="$(echo "$section" | grep -cE '^\|[[:space:]]+[0-9]+[[:space:]]+\|')" || true
    [ "$step_rows" -eq 35 ] \
        || fail "CHECK ${check_num}: [${label}] expected 35 per-step data rows, found ${step_rows}"
    echo "[PASS] CHECK ${check_num}b — ${label} per-step table has exactly 35 data rows"

    # -- Peak VRAM (contributes to check 8) -------------------------------------
    echo "$section" | grep -qi 'Peak VRAM' \
        || fail "CHECK 8: [${label}] 'Peak VRAM' not found in ${label} section"
    echo "[PASS] CHECK 8  — ${label} peak VRAM usage reported"
}

echo "Validating: ${REPORT}"
echo "──────────────────────────────────────────────────────────────────────────"

###############################################################################
# CHECK 1 — File exists and is non-zero size
###############################################################################
[ -f "$REPORT" ] \
    || fail "CHECK 1: file '${REPORT}' does not exist"
[ -s "$REPORT" ] \
    || fail "CHECK 1: file '${REPORT}' is empty (zero bytes)"
echo "[PASS] CHECK 1  — File exists and is non-zero size"

###############################################################################
# CHECK 2 — GPU device name mentions MI300X or gfx942
# Strategy: find lines containing "GPU" then check for the device identifiers.
# The two-stage pipe avoids matching hostnames like "mi300x-node" on non-GPU
# lines while remaining simple.
###############################################################################
grep -i 'gpu' "$REPORT" | grep -qiE 'MI300X|gfx942' \
    || fail "CHECK 2: no GPU device name containing 'MI300X' or 'gfx942' found"
echo "[PASS] CHECK 2  — GPU device name (MI300X / gfx942) present"

###############################################################################
# CHECK 3 — ROCm version string (e.g. "ROCm 6.1.0" or "rocm6.1")
# Must find a line with "ROCm" (case-insensitive) AND a version number N.N…
###############################################################################
grep -i 'rocm' "$REPORT" | grep -qE '[0-9]+\.[0-9]' \
    || fail "CHECK 3: no ROCm version string found (expected 'ROCm' with a version like N.N)"
echo "[PASS] CHECK 3  — ROCm version string present"

###############################################################################
# CHECK 4 — PyTorch version string
###############################################################################
grep -i 'pytorch' "$REPORT" | grep -qE '[0-9]+\.[0-9]' \
    || fail "CHECK 4: no PyTorch version string found (expected 'PyTorch' with a version number)"
echo "[PASS] CHECK 4  — PyTorch version string present"

###############################################################################
# CHECK 5 — Python version string
# Excludes lines that only say "PyTorch" (so the PyTorch row can't double-count).
###############################################################################
grep -i 'python' "$REPORT" | grep -iv 'pytorch' | grep -qE '[0-9]+\.[0-9]' \
    || fail "CHECK 5: no Python version string found (expected 'Python' with a version number)"
echo "[PASS] CHECK 5  — Python version string present"

###############################################################################
# CHECK 6 — BF16 section: total inference time + 35 per-step rows
###############################################################################
validate_run_section "BF16" 6

###############################################################################
# CHECK 7 — FP16 section: total inference time + 35 per-step rows
###############################################################################
validate_run_section "FP16" 7

# CHECK 8 — Peak VRAM for both runs is verified inside validate_run_section.

###############################################################################
# CHECK 9 — Side-by-side comparison table exists
# The section heading must be "## BF16 vs FP16 Comparison" and the table must
# reference both precisions and contain at least one data row.
###############################################################################
CMP_SECTION="$(get_section "$REPORT" "BF16 vs FP16 Comparison")"
[ -n "$CMP_SECTION" ] \
    || fail "CHECK 9: '## BF16 vs FP16 Comparison' section not found"

echo "$CMP_SECTION" | grep -qi 'BF16' \
    || fail "CHECK 9: comparison table does not reference BF16"
echo "$CMP_SECTION" | grep -qi 'FP16' \
    || fail "CHECK 9: comparison table does not reference FP16"

# At least one data row: a pipe-delimited line that is not the separator (---).
cmp_data_rows="$(echo "$CMP_SECTION" | grep -cE '^\|[^|]+\|[^-]+\|' || true)"
[ "$cmp_data_rows" -ge 1 ] \
    || fail "CHECK 9: comparison table contains no data rows"
echo "[PASS] CHECK 9  — Side-by-side BF16 vs FP16 comparison table present"

###############################################################################
# CHECK 10 — No timing field contains 'N/A', 'placeholder', or exactly '0.0'
# Scans ALL table rows (lines starting with '|') across the entire report.
###############################################################################

# 10a — 'N/A' anywhere in a table row (case-insensitive, word-bounded)
bad_na="$(grep -niE '^[|].*[^a-zA-Z]N/A([^a-zA-Z]|$)' "$REPORT" | head -5 || true)"
[ -z "$bad_na" ] \
    || fail "CHECK 10: 'N/A' found in timing field(s):
${bad_na}"

# 10b — 'placeholder' anywhere in a table row (case-insensitive)
bad_ph="$(grep -niE '^[|].*placeholder' "$REPORT" | head -5 || true)"
[ -z "$bad_ph" ] \
    || fail "CHECK 10: 'placeholder' found in timing field(s):
${bad_ph}"

# 10c — Exactly '0.0' as a cell value.
# Pattern: a table-cell boundary "|" followed by optional spaces, then "0.0",
# then optional unit suffix ("s", " s"), then optional spaces, then "|".
# This avoids false positives on legitimate values like "0.012", "40.0", etc.
bad_zero="$(grep -nE '^[|]' "$REPORT" \
    | grep -E '[|][[:space:]]*0\.0[[:space:]]*(s[[:space:]]*)?[|]' \
    | head -5 || true)"
[ -z "$bad_zero" ] \
    || fail "CHECK 10: exact '0.0' found as a timing value in table field(s):
${bad_zero}"

echo "[PASS] CHECK 10 — No 'N/A', 'placeholder', or exact '0.0' in any timing field"

###############################################################################
# ALL CHECKS PASSED
###############################################################################
echo "──────────────────────────────────────────────────────────────────────────"
echo "REPORT VALIDATION PASSED"
exit 0
