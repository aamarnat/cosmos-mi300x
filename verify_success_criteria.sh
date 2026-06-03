#!/usr/bin/env bash
# verify_success_criteria.sh
# Read-only verification of all ticket success criteria.
# Prints PASS/FAIL for each check. Exits 0 only if ALL pass, 1 otherwise.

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

pass() { echo "PASS: $1"; }
fail() { echo "FAIL: $1"; all_pass=false; }

# ---------- Check 1: /workspace/Cosmos is a git repo ----------
if git -C "${COSMOS_DIR}" rev-parse --is-inside-work-tree &>/dev/null; then
  pass "Check 1 — ${COSMOS_DIR} exists and is a git repo"
else
  fail "Check 1 — ${COSMOS_DIR} does not exist or is not a git repo"
fi

# ---------- Check 2: AUDIT_COMPLETE.md exists and is non-empty ----------
if [[ -s "${AUDIT_FILE}" ]]; then
  pass "Check 2 — ${AUDIT_FILE} exists and is non-empty"
else
  if [[ -e "${AUDIT_FILE}" ]]; then
    fail "Check 2 — ${AUDIT_FILE} exists but is empty"
  else
    fail "Check 2 — ${AUDIT_FILE} does not exist"
  fi
fi

# ---------- Check 3: AUDIT_COMPLETE.md contains valid Cosmos commit hash ----------
if [[ -f "${AUDIT_FILE}" ]]; then
  hash_line=$(grep -m1 -i '^Cosmos commit:' "${AUDIT_FILE}" 2>/dev/null || true)
  if [[ -n "${hash_line}" ]]; then
    extracted_hash=$(echo "${hash_line}" | grep -oP '[0-9a-fA-F]{40}' | head -1 || true)
    if [[ -n "${extracted_hash}" ]]; then
      pass "Check 3 — AUDIT_COMPLETE.md contains Cosmos commit hash: ${extracted_hash}"
    else
      fail "Check 3 — 'Cosmos commit:' line found but no valid 40-char hex hash (got: ${hash_line})"
    fi
  else
    fail "Check 3 — No line starting with 'Cosmos commit:' found in ${AUDIT_FILE}"
  fi
else
  fail "Check 3 — Cannot check commit hash because ${AUDIT_FILE} does not exist"
fi

# ---------- Check 4: All 8 grep output files exist ----------
check4_pass=true
missing_files=()
for f in "${GREP_FILES[@]}"; do
  if [[ ! -e "${AUDIT_DIR}/${f}" ]]; then
    check4_pass=false
    missing_files+=("${f}")
  fi
done

if ${check4_pass}; then
  pass "Check 4 — All 8 grep output files exist in ${AUDIT_DIR}"
else
  fail "Check 4 — Missing grep output files: ${missing_files[*]}"
fi

# ---------- Check 5: flash_attn_hits.txt and apex_hits.txt are valid ----------
for f in flash_attn_hits.txt apex_hits.txt; do
  fpath="${AUDIT_DIR}/${f}"
  if [[ ! -e "${fpath}" ]]; then
    fail "Check 5 — ${f} does not exist (cannot validate content)"
    continue
  fi

  size=$(stat -c%s "${fpath}" 2>/dev/null || echo "0")
  if [[ "${size}" -eq 0 ]]; then
    pass "Check 5 — ${f} is explicitly empty (0 bytes, no matches)"
  else
    has_file_line=$(grep -cP '^.+:\d+' "${fpath}" 2>/dev/null || echo "0")
    has_placeholder=$(grep -ciP '(placeholder|<hash>|TODO|no results|N/A)' "${fpath}" 2>/dev/null || echo "0")

    if [[ "${has_file_line}" -gt 0 && "${has_placeholder}" -eq 0 ]]; then
      pass "Check 5 — ${f} contains ${has_file_line} file:line entries (valid)"
    elif [[ "${has_file_line}" -gt 0 && "${has_placeholder}" -gt 0 ]]; then
      fail "Check 5 — ${f} has file:line entries but also contains placeholder text"
    else
      fail "Check 5 — ${f} is non-empty but contains no file:line entries (possible placeholder content)"
    fi
  fi
done

# ---------- Check 6: cuda_audit_summary.txt exists ----------
if [[ -e "${SUMMARY_FILE}" ]]; then
  pass "Check 6 — ${SUMMARY_FILE} exists"
else
  fail "Check 6 — ${SUMMARY_FILE} does not exist"
fi

# ---------- Final verdict ----------
echo ""
if ${all_pass}; then
  echo "========================================="
  echo "  ALL CHECKS PASSED"
  echo "========================================="
  exit 0
else
  echo "========================================="
  echo "  ONE OR MORE CHECKS FAILED"
  echo "========================================="
  exit 1
fi