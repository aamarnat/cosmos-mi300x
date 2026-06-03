#!/usr/bin/env bash
# verify_success_criteria.sh
# ---------------------------------------------------------------
# Read-only verification of all ticket success criteria.
# Prints PASS/FAIL for each check.  Exits 0 only if ALL pass, 1 otherwise.
# This script does NOT create or modify any files.
# ---------------------------------------------------------------

set -uo pipefail

COSMOS_DIR="/workspace/Cosmos"
AUDIT_DIR="${COSMOS_DIR}/audit"
AUDIT_FILE="${AUDIT_DIR}/AUDIT_COMPLETE.md"
SUMMARY_FILE="${AUDIT_DIR}/cuda_audit_summary.txt"

GREP_FILES=(
  flash_attn_hits.txt
  apex_hits.txt
  te_hits.txt
  xformers_hits.txt
  triton_hits.txt
  cuda_device_hits.txt
  cuda_specific_hits.txt
  nccl_hits.txt
)

all_pass=true
total_checks=0
passed_checks=0

pass() {
  total_checks=$((total_checks + 1))
  passed_checks=$((passed_checks + 1))
  printf "PASS: %s\n" "$1"
}

fail() {
  total_checks=$((total_checks + 1))
  printf "FAIL: %s\n" "$1"
  all_pass=false
}

echo "============================================"
echo "  Verification Script - Success Criteria"
echo "============================================"
echo ""

# ---------- Check 1: /workspace/Cosmos is a git repo ----------
if [ -d "${COSMOS_DIR}" ] && git -C "${COSMOS_DIR}" rev-parse --is-inside-work-tree >/dev/null 2>&1; then
  pass "Check 1 - ${COSMOS_DIR} exists and is a git repo"
else
  fail "Check 1 - ${COSMOS_DIR} does not exist or is not a git repo"
fi

# ---------- Check 2: AUDIT_COMPLETE.md exists and is non-empty ----------
if [ -s "${AUDIT_FILE}" ]; then
  pass "Check 2 - ${AUDIT_FILE} exists and is non-empty"
elif [ -e "${AUDIT_FILE}" ]; then
  fail "Check 2 - ${AUDIT_FILE} exists but is empty (0 bytes)"
else
  fail "Check 2 - ${AUDIT_FILE} does not exist"
fi

# ---------- Check 3: AUDIT_COMPLETE.md contains valid Cosmos commit hash ----------
if [ -f "${AUDIT_FILE}" ]; then
  # Look for a line starting with "Cosmos commit:" followed by a 40-char hex hash
  hash_line="$(grep -m1 -i '^Cosmos commit:' "${AUDIT_FILE}" 2>/dev/null || true)"
  if [ -n "${hash_line}" ]; then
    # Extract exactly a 40-char hex string (not inside angle brackets = not a placeholder)
    extracted_hash="$(echo "${hash_line}" | grep -oE '[0-9a-fA-F]{40}' | head -1 || true)"
    if [ -n "${extracted_hash}" ]; then
      # Double-check it is not wrapped in <> (placeholder like <abc123...>)
      if echo "${hash_line}" | grep -qE "<${extracted_hash}>" 2>/dev/null; then
        fail "Check 3 - 'Cosmos commit:' line has hash wrapped in angle brackets (placeholder)"
      else
        pass "Check 3 - AUDIT_COMPLETE.md contains Cosmos commit hash: ${extracted_hash}"
      fi
    else
      fail "Check 3 - 'Cosmos commit:' line found but no valid 40-char hex hash (line: ${hash_line})"
    fi
  else
    fail "Check 3 - No line starting with 'Cosmos commit:' found in ${AUDIT_FILE}"
  fi
else
  fail "Check 3 - Cannot check commit hash - ${AUDIT_FILE} does not exist"
fi

# ---------- Check 4: All 8 grep output files exist ----------
check4_pass=true
missing_files=""
for f in "${GREP_FILES[@]}"; do
  if [ ! -e "${AUDIT_DIR}/${f}" ]; then
    check4_pass=false
    missing_files="${missing_files} ${f}"
  fi
done

if ${check4_pass}; then
  pass "Check 4 - All 8 grep output files exist in ${AUDIT_DIR}/"
else
  fail "Check 4 - Missing grep output files:${missing_files}"
fi

# ---------- Check 5: flash_attn_hits.txt and apex_hits.txt are valid ----------
# Each must either be 0 bytes (explicitly empty) OR contain actual file:line entries
# They must NOT contain placeholder text.
for f in flash_attn_hits.txt apex_hits.txt; do
  fpath="${AUDIT_DIR}/${f}"
  if [ ! -e "${fpath}" ]; then
    fail "Check 5 (${f}) - file does not exist, cannot validate"
    continue
  fi

  file_size="$(wc -c < "${fpath}" 2>/dev/null || echo 0)"
  # Trim whitespace from wc output (some implementations pad with spaces)
  file_size="$(echo "${file_size}" | tr -d '[:space:]')"

  if [ "${file_size}" -eq 0 ]; then
    # Explicitly empty is valid (means zero grep matches)
    pass "Check 5 (${f}) - file is explicitly empty (0 bytes, no matches)"
  else
    # Non-empty: must contain file:line entries and no placeholder junk
    has_file_line="$(grep -cE '^.+:[0-9]+' "${fpath}" 2>/dev/null || echo 0)"
    has_placeholder="$(grep -ciE '(placeholder|<hash>|TODO|no results|N/A)' "${fpath}" 2>/dev/null || echo 0)"

    if [ "${has_file_line}" -gt 0 ] && [ "${has_placeholder}" -eq 0 ]; then
      pass "Check 5 (${f}) - contains ${has_file_line} file:line entries (valid)"
    elif [ "${has_file_line}" -gt 0 ] && [ "${has_placeholder}" -gt 0 ]; then
      fail "Check 5 (${f}) - has file:line entries but also contains placeholder text"
    else
      fail "Check 5 (${f}) - non-empty but contains no file:line entries (possible placeholder content)"
    fi
  fi
done

# ---------- Check 6: cuda_audit_summary.txt exists ----------
if [ -e "${SUMMARY_FILE}" ]; then
  pass "Check 6 - ${SUMMARY_FILE} exists"
else
  fail "Check 6 - ${SUMMARY_FILE} does not exist"
fi

# ---------- Final verdict ----------
echo ""
echo "============================================"
echo "  Results: ${passed_checks}/${total_checks} checks passed"
echo "============================================"

if ${all_pass}; then
  echo "  ALL CHECKS PASSED"
  echo "============================================"
  exit 0
else
  echo "  ONE OR MORE CHECKS FAILED"
  echo "============================================"
  exit 1
fi