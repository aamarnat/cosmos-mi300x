#!/usr/bin/env bash
# verify_requirements_rocm.sh — validate requirements_rocm.txt meets all acceptance criteria
set -uo pipefail

REQFILE="${1:-requirements_rocm.txt}"

PASSED=0
FAILED=0

pass() { echo "PASS: $1"; (( PASSED++ )); }
fail() { echo "FAIL: $1"; (( FAILED++ )); }

# -----------------------------------------------------------------------
# 1. Check file exists
# -----------------------------------------------------------------------
if [[ -f "$REQFILE" ]]; then
    pass "requirements_rocm.txt exists"
else
    fail "not found"
    # Nothing else to check — bail out early.
    echo ""
    echo "===== SUMMARY ====="
    echo "Passed: $PASSED / $(( PASSED + FAILED ))"
    echo "Failed: $FAILED / $(( PASSED + FAILED ))"
    echo "Overall: FAIL"
    exit 1
fi

# -----------------------------------------------------------------------
# 2. Check no nvidia-* packages are active (uncommented)
# -----------------------------------------------------------------------
if grep -qE '^[^#]*nvidia-' "$REQFILE"; then
    fail "found active nvidia-* packages"
else
    pass "no active nvidia-* packages"
fi

# -----------------------------------------------------------------------
# 3. Check flash-attn has explanatory comment
# -----------------------------------------------------------------------
# We look for a commented line that mentions flash-attn/flash_attn AND
# contains some explanatory text (more than just the bare package name).
if grep -iE '^#.*flash.attn' "$REQFILE" | grep -qiE '(removed|cuda|rocm|build|fork|install|not)'; then
    pass "flash-attn has explanatory comment"
else
    fail "flash-attn missing explanatory comment"
fi

# -----------------------------------------------------------------------
# 4. Check xformers has explanatory comment
# -----------------------------------------------------------------------
if grep -iE '^#.*xformers' "$REQFILE" | grep -qiE '(removed|cuda|rocm|build|source|omit|not)'; then
    pass "xformers has explanatory comment"
else
    fail "xformers missing explanatory comment"
fi

# -----------------------------------------------------------------------
# 5. Check triton handling
#    Either: (a) commented out with an explanation, OR
#            (b) pinned to a ROCm fork (e.g. pytorch-triton-rocm, triton-rocm)
# -----------------------------------------------------------------------
triton_ok=0

# (a) Commented-out triton with explanation
if grep -iE '^#.*triton' "$REQFILE" | grep -qiE '(removed|cuda|rocm|replaced|upstream|build|fork)'; then
    triton_ok=1
fi

# (b) Active ROCm triton fork package
if grep -qiE '^[^#]*(triton-rocm|pytorch-triton-rocm)' "$REQFILE"; then
    triton_ok=1
fi

if (( triton_ok )); then
    pass "triton handling correct (commented with explanation and/or ROCm fork pinned)"
else
    fail "triton handling incorrect — expected comment with explanation or ROCm fork pin"
fi

# -----------------------------------------------------------------------
# 6. Check header block exists (first 5 lines mention ROCm/rocm)
# -----------------------------------------------------------------------
if head -n 5 "$REQFILE" | grep -qi 'rocm'; then
    pass "header block references ROCm"
else
    fail "header block does not reference ROCm — file may not be properly marked as patched"
fi

# -----------------------------------------------------------------------
# 7. Check file is not empty and has reasonable content (≥ 5 lines)
# -----------------------------------------------------------------------
line_count=$(wc -l < "$REQFILE")
if (( line_count >= 5 )); then
    pass "file has $line_count lines (≥ 5 required)"
else
    fail "file has only $line_count lines (expected ≥ 5)"
fi

# -----------------------------------------------------------------------
# 8. Final summary
# -----------------------------------------------------------------------
total=$(( PASSED + FAILED ))
echo ""
echo "===== SUMMARY ====="
echo "Passed: $PASSED / $total"
echo "Failed: $FAILED / $total"
if (( FAILED == 0 )); then
    echo "Overall: PASS"
    exit 0
else
    echo "Overall: FAIL"
    exit 1
fi
