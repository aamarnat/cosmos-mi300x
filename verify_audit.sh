#!/usr/bin/env bash
# verify_audit.sh — self-contained test harness for audit_deps.py
# Usage: bash verify_audit.sh
# Exit: 0 if all checks pass, 1 otherwise.

set -uo pipefail

FAIL_COUNT=0
trap 'rm -f test_requirements.txt' EXIT

# ── Helper ────────────────────────────────────────────────────────────────────

check_contains() {
    local label="$1"
    local pattern="$2"
    local text="$3"
    if echo "$text" | grep -qF "$pattern"; then
        echo "PASS: $label"
    else
        echo "FAIL: $label — expected to find: $pattern"
        (( FAIL_COUNT++ )) || true
    fi
}

# ── Step 1: Check file exists ────────────────────────────────────────────────

if [[ -f "audit_deps.py" ]]; then
    echo "PASS: audit_deps.py exists"
else
    echo "FAIL: audit_deps.py not found"
    echo "RESULT: FAIL"
    exit 1
fi

# ── Step 2: Create mock requirements.txt ─────────────────────────────────────

cat > test_requirements.txt << 'REQ'
numpy>=1.24
pyyaml
nvidia-cublas-cu12
flash-attn
xformers
triton
REQ

# ── Step 3: Run audit_deps.py (capture stdout AND stderr) ────────────────────

STDERR_FILE=$(mktemp)
set +e
OUTPUT=$(python3 audit_deps.py --req-file test_requirements.txt 2>"$STDERR_FILE")
EXIT_CODE=$?
set -e
STDERR=$(cat "$STDERR_FILE")
rm -f "$STDERR_FILE"

if [[ -n "$STDERR" ]]; then
    echo "[audit_deps.py stderr]: $STDERR"
fi

# ── Step 4: Validate output format ───────────────────────────────────────────

check_contains "headers contain 'package'" "package" "$OUTPUT"
check_contains "headers contain 'ROCm-safe?'" "ROCm-safe?" "$OUTPUT"
check_contains "headers contain 'action-needed'" "action-needed" "$OUTPUT"
check_contains "nvidia-cublas-cu12 present" "nvidia-cublas-cu12" "$OUTPUT"
check_contains "numpy present" "numpy" "$OUTPUT"

# ── Step 5: Validate exit code ───────────────────────────────────────────────

if [[ "$EXIT_CODE" -eq 1 ]]; then
    echo "PASS: exit code is 1 as expected"
else
    echo "FAIL: expected exit code 1, got $EXIT_CODE"
    (( FAIL_COUNT++ )) || true
fi

# ── Step 6: Validate RESULT line ─────────────────────────────────────────────

check_contains "output contains RESULT: FAIL" "RESULT: FAIL" "$OUTPUT"

# ── Step 7: Cleanup ──────────────────────────────────────────────────────────

rm -f test_requirements.txt

# ── Step 8: Final summary ────────────────────────────────────────────────────

if [[ "$FAIL_COUNT" -eq 0 ]]; then
    echo "ALL CHECKS PASSED"
    exit 0
else
    echo "SOME CHECKS FAILED ($FAIL_COUNT failures)"
    exit 1
fi
