#!/usr/bin/env bash
# verify_requirements_rocm.sh
# Validates that requirements_rocm.txt meets all ROCm-compat acceptance criteria.
# Usage: bash verify_requirements_rocm.sh [path/to/requirements_rocm.txt]
# Exit code: 0 = all checks passed, 1 = one or more checks failed.

set -euo pipefail

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
TARGET="${1:-requirements_rocm.txt}"
PASS=0
FAIL=0

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
pass() { echo "PASS: $*"; (( PASS++ )) || true; }
fail() { echo "FAIL: $*"; (( FAIL++ )) || true; }

# ---------------------------------------------------------------------------
# 1. File exists
# ---------------------------------------------------------------------------
if [[ -f "$TARGET" ]]; then
    pass "requirements_rocm.txt exists"
else
    fail "requirements_rocm.txt not found (looked for: $TARGET)"
    echo ""
    echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
    echo "SUMMARY  passed=0  failed=1  →  OVERALL: FAIL"
    echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
    exit 1
fi

# ---------------------------------------------------------------------------
# 2. No active (uncommented) nvidia-* packages
# ---------------------------------------------------------------------------
active_nvidia=$(grep -E '^[^#]*nvidia-' "$TARGET" || true)
if [[ -z "$active_nvidia" ]]; then
    pass "no active nvidia-* packages"
else
    fail "found active nvidia-* packages:"
    echo "$active_nvidia" | sed 's/^/       /'
fi

# ---------------------------------------------------------------------------
# 3. flash-attn has an explanatory comment
# ---------------------------------------------------------------------------
# Expect at least one line that is a comment AND mentions flash-attn.
flash_commented=$(grep -iE '^[[:space:]]*#.*flash.attn' "$TARGET" || true)
if [[ -n "$flash_commented" ]]; then
    pass "flash-attn has explanatory comment"
else
    fail "flash-attn: no commented explanation found (expected a '# flash-attn: ...' line)"
fi

# ---------------------------------------------------------------------------
# 4. xformers has an explanatory comment
# ---------------------------------------------------------------------------
xformers_commented=$(grep -iE '^[[:space:]]*#.*xformers' "$TARGET" || true)
if [[ -n "$xformers_commented" ]]; then
    pass "xformers has explanatory comment"
else
    fail "xformers: no commented explanation found (expected a '# xformers: ...' line)"
fi

# ---------------------------------------------------------------------------
# 5. triton handling — commented out with explanation OR pinned to a ROCm fork
# ---------------------------------------------------------------------------
# Accept either:
#   a) a comment line mentioning triton (explaining it was replaced/removed), OR
#   b) an active install of a ROCm triton variant (pytorch-triton-rocm, triton-rocm, etc.)
triton_comment=$(grep -iE '^[[:space:]]*#.*triton' "$TARGET" || true)
triton_active_rocm=$(grep -iE '^[^#]*(pytorch-triton-rocm|triton-rocm|triton.*rocm|rocm.*triton)' "$TARGET" || true)

if [[ -n "$triton_comment" || -n "$triton_active_rocm" ]]; then
    pass "triton handling is correct (commented with explanation or pinned to ROCm fork)"
else
    fail "triton: neither commented out with explanation nor pinned to a ROCm fork"
fi

# ---------------------------------------------------------------------------
# 6. Header block mentions ROCm
# ---------------------------------------------------------------------------
# Check the first 10 lines for 'ROCm' or 'rocm'.
header_rocm=$(head -10 "$TARGET" | grep -iE 'rocm' || true)
if [[ -n "$header_rocm" ]]; then
    pass "header block contains ROCm indicator"
else
    fail "header block (first 10 lines) does not mention 'ROCm' — file may not be the patched variant"
fi

# ---------------------------------------------------------------------------
# 7. File is not empty and has reasonable content (≥ 5 lines)
# ---------------------------------------------------------------------------
line_count=$(wc -l < "$TARGET")
if (( line_count >= 5 )); then
    pass "file has reasonable content ($line_count lines, minimum is 5)"
else
    fail "file has only $line_count line(s) — expected at least 5"
fi

# ---------------------------------------------------------------------------
# 8. Final summary
# ---------------------------------------------------------------------------
total=$(( PASS + FAIL ))
echo ""
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
printf "SUMMARY  passed=%d  failed=%d  total=%d\n" "$PASS" "$FAIL" "$total"
if (( FAIL == 0 )); then
    echo "OVERALL: PASS ✓"
    echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
    exit 0
else
    echo "OVERALL: FAIL ✗"
    echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
    exit 1
fi
