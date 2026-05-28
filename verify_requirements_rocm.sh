#!/usr/bin/env bash
# verify_requirements_rocm.sh — Validate that requirements_rocm.txt meets all acceptance criteria.
# Self-contained; exits 0 if all checks pass, 1 otherwise.

set -uo pipefail

PASSED=0
FAILED=0
TARGET="${1:-requirements_rocm.txt}"

pass() {
    echo "PASS: $1"
    (( PASSED++ )) || true
}

fail() {
    echo "FAIL: $1"
    (( FAILED++ )) || true
}

# ---------- Check 1: File exists ----------
if [[ -f "$TARGET" ]]; then
    pass "requirements_rocm.txt exists"
else
    fail "requirements_rocm.txt not found (looked for: $TARGET)"
    # Cannot continue without the file; print summary and exit.
    echo ""
    echo "========================================="
    echo "Summary: $PASSED passed, $FAILED failed — overall FAIL"
    echo "========================================="
    exit 1
fi

# ---------- Check 2: No active (uncommented) nvidia-* packages ----------
if grep -qE '^[^#]*nvidia-' "$TARGET"; then
    fail "found active nvidia-* packages in $TARGET"
    echo "  Offending lines:"
    grep -nE '^[^#]*nvidia-' "$TARGET" | sed 's/^/    /'
else
    pass "no active nvidia-* packages"
fi

# ---------- Check 3: flash-attn has explanatory comment ----------
# We look for a commented line that mentions flash-attn/flash_attn with some
# explanatory text (not just a bare package name).
if grep -iqE '^#.*flash.attn' "$TARGET"; then
    # Ensure there is actual explanation text beyond the package name itself.
    if grep -iqE '^#.*flash.attn.*[a-zA-Z]{2,}' "$TARGET"; then
        pass "flash-attn has explanatory comment"
    else
        fail "flash-attn comment found but lacks explanation in $TARGET"
    fi
else
    fail "no commented flash-attn entry with explanation found in $TARGET"
fi

# ---------- Check 4: xformers has explanatory comment ----------
if grep -iqE '^#.*xformers' "$TARGET"; then
    if grep -iqE '^#.*xformers.*[a-zA-Z]{2,}' "$TARGET"; then
        pass "xformers has explanatory comment"
    else
        fail "xformers comment found but lacks explanation in $TARGET"
    fi
else
    fail "no commented xformers entry with explanation found in $TARGET"
fi

# ---------- Check 5: triton handling ----------
# Triton should be either:
#   (a) commented out with an explanation, OR
#   (b) pinned to a ROCm-specific fork/build (URL containing 'rocm' or package like 'triton-rocm').
triton_commented=false
triton_rocm_pinned=false

if grep -iqE '^#.*triton' "$TARGET"; then
    # Verify the comment carries an explanation (more than just the bare name).
    if grep -iqE '^#.*triton.*[a-zA-Z]{2,}' "$TARGET"; then
        triton_commented=true
    fi
fi

if grep -iqE '^[^#]*(triton.*rocm|rocm.*triton)' "$TARGET" || \
   grep -iqE '^[^#]*triton.*\.whl' "$TARGET" || \
   grep -iqE '^[^#]*--index-url.*rocm.*triton' "$TARGET"; then
    triton_rocm_pinned=true
fi

if $triton_commented || $triton_rocm_pinned; then
    pass "triton is properly handled (commented with explanation or pinned to ROCm fork)"
else
    fail "triton is neither commented-out with explanation nor pinned to a ROCm fork in $TARGET"
fi

# ---------- Check 6: Header block mentions ROCm ----------
# Check the first 5 lines for 'ROCm' or 'rocm'.
if head -n 5 "$TARGET" | grep -qi 'rocm'; then
    pass "header block mentions ROCm"
else
    fail "first 5 lines of $TARGET do not mention ROCm/rocm — missing header block"
fi

# ---------- Check 7: File is not empty and has reasonable content ----------
line_count=$(wc -l < "$TARGET")
if [[ "$line_count" -ge 5 ]]; then
    pass "file has $line_count lines (≥ 5 required)"
else
    fail "file has only $line_count lines in $TARGET (expected at least 5)"
fi

# ---------- Check 8: Final summary ----------
total=$(( PASSED + FAILED ))
echo ""
echo "========================================="
if [[ "$FAILED" -eq 0 ]]; then
    echo "Summary: $PASSED/$total checks passed — overall PASS"
    echo "========================================="
    exit 0
else
    echo "Summary: $PASSED/$total checks passed, $FAILED failed — overall FAIL"
    echo "========================================="
    exit 1
fi
