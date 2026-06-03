#!/usr/bin/env bash
FAILURES=0
pass() { echo "PASS: $1"; }
fail() { echo "FAIL: $1"; FAILURES=$((FAILURES + 1)); }

echo "=== Audit Verification ==="

# Check 1: git repo
if git -C /workspace/Cosmos rev-parse --is-inside-work-tree 2>/dev/null | grep -q true; then
  pass "/workspace/Cosmos is a git repo"
else
  fail "/workspace/Cosmos is NOT a git repo"
fi

# Check 2: AUDIT_COMPLETE.md exists and non-empty
AC="/workspace/Cosmos/audit/AUDIT_COMPLETE.md"
if [ -s "$AC" ]; then
  pass "AUDIT_COMPLETE.md exists and is non-empty"
else
  fail "AUDIT_COMPLETE.md missing or empty"
fi

# Check 3: commit hash line
if [ -f "$AC" ] && grep -qE '^Cosmos commit: [0-9a-f]{40}$' "$AC" 2>/dev/null; then
  pass "AUDIT_COMPLETE.md contains valid commit hash line"
else
  fail "AUDIT_COMPLETE.md missing valid commit hash (need: ^Cosmos commit: <40-hex>$)"
fi

# Check 4: 8 audit hit files exist
AUDIT_DIR="/workspace/Cosmos/audit"
for f in flash_attn_hits.txt apex_hits.txt te_hits.txt xformers_hits.txt triton_hits.txt cuda_device_hits.txt cuda_specific_hits.txt nccl_hits.txt; do
  if [ -f "$AUDIT_DIR/$f" ]; then
    pass "$f exists"
  else
    fail "$f is missing"
  fi
done

# Check 5: flash_attn_hits.txt and apex_hits.txt content validation
for f in flash_attn_hits.txt apex_hits.txt; do
  fp="$AUDIT_DIR/$f"
  if [ ! -f "$fp" ]; then
    continue  # already reported FAIL above
  fi
  if [ ! -s "$fp" ]; then
    pass "$f is empty (0 bytes) — acceptable"
  elif grep -qE '.*:.*[0-9].*' "$fp" 2>/dev/null; then
    pass "$f contains valid grep-style hits"
  else
    fail "$f has content but no valid file:line patterns"
  fi
done

# Check 6: cuda_audit_summary.txt exists
if [ -f "$AUDIT_DIR/cuda_audit_summary.txt" ]; then
  pass "cuda_audit_summary.txt exists"
else
  fail "cuda_audit_summary.txt is missing"
fi

echo ""
echo "=== Summary ==="
echo "Failures: $FAILURES"
if [ "$FAILURES" -eq 0 ]; then
  echo "RESULT: ALL PASSED"
  exit 0
else
  echo "RESULT: SOME CHECKS FAILED"
  exit 1
fi
