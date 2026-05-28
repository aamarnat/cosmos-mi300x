#!/usr/bin/env bash
# verify_audit.sh — self-contained test harness for audit_deps.py
# Usage: bash verify_audit.sh
# Exit: 0 if all checks pass, 1 otherwise.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
AUDIT="$SCRIPT_DIR/audit_deps.py"
TEST_REQ="$SCRIPT_DIR/test_requirements.txt"

PASS_COUNT=0
FAIL_COUNT=0

# ── helpers ────────────────────────────────────────────────────────────────────
pass() { echo "PASS: $*"; (( PASS_COUNT++ )) || true; }
fail() { echo "FAIL: $*"; (( FAIL_COUNT++ )) || true; }

check_contains() {
    local label="$1" needle="$2" haystack="$3"
    if echo "$haystack" | grep -qF "$needle"; then
        pass "$label"
    else
        fail "$label — expected to find: $needle"
    fi
}

check_not_contains() {
    local label="$1" needle="$2" haystack="$3"
    if ! echo "$haystack" | grep -qF "$needle"; then
        pass "$label"
    else
        fail "$label — did NOT expect to find: $needle"
    fi
}

# ── 1. Check audit_deps.py exists and is executable ───────────────────────────
echo "=== Check 1: file existence ==="
if [[ -f "$AUDIT" ]]; then
    pass "audit_deps.py exists"
else
    fail "audit_deps.py not found"
fi

# ── 2. Create mock requirements.txt ───────────────────────────────────────────
echo ""
echo "=== Check 2: create mock requirements file ==="
cat > "$TEST_REQ" << 'REQ'
# safe packages
numpy>=1.24
pyyaml

# CUDA-only / unsafe packages
nvidia-cublas-cu12
flash-attn
xformers
triton
REQ

if [[ -f "$TEST_REQ" ]]; then
    pass "test_requirements.txt created"
else
    fail "test_requirements.txt was not created"
fi

# ── 3. Run audit_deps.py against the mock file ────────────────────────────────
echo ""
echo "=== Check 3: run audit_deps.py ==="

# Capture stdout; preserve the real exit code even under set -e.
# Temporarily disable errexit so a non-zero return doesn't abort the script.
set +e
OUTPUT=$(python3 "$AUDIT" --req-file "$TEST_REQ" 2>/dev/null)
EXIT_CODE=$?
set -e

if [[ -n "$OUTPUT" ]]; then
    pass "audit_deps.py produced output"
else
    fail "audit_deps.py produced no output"
fi

# ── 4. Validate output format ─────────────────────────────────────────────────
echo ""
echo "=== Check 4: output format ==="

check_contains "headers contain 'package'"           "package"           "$OUTPUT"
check_contains "headers contain 'installed-version'" "installed-version" "$OUTPUT"
check_contains "headers contain 'ROCm-safe?'"        "ROCm-safe?"        "$OUTPUT"
check_contains "headers contain 'action-needed'"     "action-needed"     "$OUTPUT"

# nvidia-cublas-cu12 must appear and be marked NOT safe (value is "NO")
if echo "$OUTPUT" | grep -qF "nvidia-cublas-cu12" && \
   echo "$OUTPUT" | grep    "nvidia-cublas-cu12" | grep -qF "NO"; then
    pass "nvidia-cublas-cu12 appears and is marked NOT ROCm-safe"
else
    fail "nvidia-cublas-cu12 not found or not marked as NOT ROCm-safe"
fi

# numpy must appear and be marked safe (value is "yes")
if echo "$OUTPUT" | grep -qF "numpy" && \
   echo "$OUTPUT" | grep    "numpy" | grep -qF "yes"; then
    pass "numpy appears and is marked ROCm-safe"
else
    fail "numpy not found or not marked as ROCm-safe"
fi

# ── 5. Validate exit code ─────────────────────────────────────────────────────
echo ""
echo "=== Check 5: exit code ==="
if [[ "$EXIT_CODE" -eq 1 ]]; then
    pass "exit code is 1 as expected"
else
    fail "unexpected exit code: got $EXIT_CODE, expected 1"
fi

# ── 6. Validate RESULT line ───────────────────────────────────────────────────
echo ""
echo "=== Check 6: RESULT line ==="
check_contains "stdout contains 'RESULT: FAIL'" "RESULT: FAIL" "$OUTPUT"

# ── 7. Cleanup ────────────────────────────────────────────────────────────────
echo ""
echo "=== Check 7: cleanup ==="
rm -f "$TEST_REQ"
if [[ ! -f "$TEST_REQ" ]]; then
    pass "test_requirements.txt removed"
else
    fail "test_requirements.txt was not removed"
fi

# ── 8. Final summary ──────────────────────────────────────────────────────────
echo ""
echo "======================================"
TOTAL=$(( PASS_COUNT + FAIL_COUNT ))
echo "Results: $PASS_COUNT/$TOTAL checks passed"
if [[ "$FAIL_COUNT" -eq 0 ]]; then
    echo "ALL CHECKS PASSED"
    exit 0
else
    echo "SOME CHECKS FAILED"
    exit 1
fi
