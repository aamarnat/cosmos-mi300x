#!/usr/bin/env bash
# =============================================================================
# verify_requirements_rocm.sh – Verification harness for generate_rocm_requirements.py
#
# Checks:
#   1. python generate_rocm_requirements.py runs and exits 0
#   2. requirements_rocm.txt exists and is non-empty
#   3. requirements_rocm.txt contains the ROCm wheel index URL
#      (download.pytorch.org/whl/rocm)
#   4. At least 3 comment lines explain replacements/skips
#      (lines containing 'REPLACED:' or 'SKIPPED')
#   5. torch appears pointing to ROCm index (not bare CUDA-only PyPI entry)
#   6. flash-attn is replaced or commented out with an explanation
#   7. triton is replaced with triton-rocm or commented out
#   8. pip install --dry-run --no-deps --only-binary=:all: -r requirements_rocm.txt exits 0
#      (all package names/specifiers are syntactically valid; --no-deps and
#      --only-binary avoid sdist build failures in GPU-less CI environments)
#
# Environment variables (all optional – sensible relative-path defaults used):
#   PYTHON               Python interpreter                  (default: python3)
#   GENERATE_SCRIPT      Path to generate_rocm_requirements.py
#                                                            (default: ./generate_rocm_requirements.py)
#   OUTPUT_REQUIREMENTS  Path to the generated file          (default: requirements_rocm.txt)
#   PIP                  pip executable                      (default: pip3)
#
# Exit codes:
#   0   All checks passed
#   1   One or more checks failed
# =============================================================================
set -uo pipefail

# ---------------------------------------------------------------------------
# Script metadata
# ---------------------------------------------------------------------------
SCRIPT_VERSION="1.0.0"
echo "============================================================="
echo " verify_requirements_rocm.sh  v${SCRIPT_VERSION}"
echo "============================================================="
echo ""

# ---------------------------------------------------------------------------
# Configuration – env-var overrides with safe relative-path defaults.
# No hardcoded absolute paths anywhere in this script.
# ---------------------------------------------------------------------------
PYTHON="${PYTHON:-python3}"
GENERATE_SCRIPT="${GENERATE_SCRIPT:-./generate_rocm_requirements.py}"
OUTPUT_REQUIREMENTS="${OUTPUT_REQUIREMENTS:-requirements_rocm.txt}"
PIP="${PIP:-pip3}"

# ---------------------------------------------------------------------------
# Print interpreter / tool versions explicitly so CI logs are self-documenting.
# ---------------------------------------------------------------------------
echo "Python  : $("${PYTHON}" --version 2>&1)"
echo "pip     : $("${PIP}" --version 2>&1)"
echo ""
echo "Generate script      : ${GENERATE_SCRIPT}"
echo "Output requirements  : ${OUTPUT_REQUIREMENTS}"
echo ""

# ---------------------------------------------------------------------------
# Shared pass/fail counters and helpers
# ---------------------------------------------------------------------------
PASS_COUNT=0
FAIL_COUNT=0

pass() {
    echo "[PASS] $1"
    (( PASS_COUNT++ )) || true
}

fail() {
    echo "[FAIL] $1"
    (( FAIL_COUNT++ )) || true
}

# ---------------------------------------------------------------------------
# Check 1 – Run generate_rocm_requirements.py; exit code must be 0
# ---------------------------------------------------------------------------
echo "============================================================="
echo "Check 1: Run generate_rocm_requirements.py (exit code 0)"
echo "============================================================="

GENERATE_EXIT=0
GENERATE_OUTPUT="$(
    OUTPUT_REQUIREMENTS="${OUTPUT_REQUIREMENTS}" \
        "${PYTHON}" "${GENERATE_SCRIPT}" 2>&1
)" || GENERATE_EXIT=$?

echo "(captured ${#GENERATE_OUTPUT} bytes from generate script, exit code ${GENERATE_EXIT})"
echo ""

if [[ "${GENERATE_EXIT}" -eq 0 ]]; then
    pass "generate_rocm_requirements.py exited with code 0"
else
    fail "generate_rocm_requirements.py exited with code ${GENERATE_EXIT} (expected 0)"
    echo ""
    echo "--- Generator output (for debugging) ---"
    echo "${GENERATE_OUTPUT}"
    echo "--- End generator output ---"
fi
echo ""

# ---------------------------------------------------------------------------
# Check 2 – requirements_rocm.txt exists and is non-empty
# ---------------------------------------------------------------------------
echo "============================================================="
echo "Check 2: ${OUTPUT_REQUIREMENTS} exists and is non-empty"
echo "============================================================="

if [[ -f "${OUTPUT_REQUIREMENTS}" ]]; then
    FILE_SIZE="$(wc -c < "${OUTPUT_REQUIREMENTS}")"
    if [[ "${FILE_SIZE}" -gt 0 ]]; then
        pass "${OUTPUT_REQUIREMENTS} exists and is non-empty (${FILE_SIZE} bytes)"
    else
        fail "${OUTPUT_REQUIREMENTS} exists but is empty (0 bytes)"
    fi
else
    fail "${OUTPUT_REQUIREMENTS} does not exist"
fi
echo ""

# Guard: if the file is missing we cannot run further content checks meaningfully,
# but we still proceed so all checks are reported.
FILE_CONTENT=""
if [[ -f "${OUTPUT_REQUIREMENTS}" ]]; then
    FILE_CONTENT="$(cat "${OUTPUT_REQUIREMENTS}")"
fi

# ---------------------------------------------------------------------------
# Check 3 – File contains the ROCm wheel index URL
# ---------------------------------------------------------------------------
echo "============================================================="
echo "Check 3: File contains 'download.pytorch.org/whl/rocm'"
echo "============================================================="

ROCM_INDEX_PATTERN="download.pytorch.org/whl/rocm"

if echo "${FILE_CONTENT}" | grep -q "${ROCM_INDEX_PATTERN}"; then
    MATCHING_LINE="$(echo "${FILE_CONTENT}" | grep "${ROCM_INDEX_PATTERN}" | head -1)"
    pass "ROCm wheel index URL found: '${MATCHING_LINE}'"
else
    fail "ROCm wheel index URL ('${ROCM_INDEX_PATTERN}') NOT found in ${OUTPUT_REQUIREMENTS}"
fi
echo ""

# ---------------------------------------------------------------------------
# Check 4 – At least 3 comment lines that explain replacements or skips
#           A qualifying line is one that starts with '#' and contains
#           'REPLACED:' or 'SKIPPED'
# ---------------------------------------------------------------------------
echo "============================================================="
echo "Check 4: At least 3 comment lines explaining replacements/skips"
echo "============================================================="

EXPLANATION_COUNT="$(
    echo "${FILE_CONTENT}" \
    | grep -cE '^#.*(REPLACED:|SKIPPED)' \
    || true
)"

if [[ "${EXPLANATION_COUNT}" -ge 3 ]]; then
    pass "Found ${EXPLANATION_COUNT} replacement/skip explanation comment lines (>= 3)"
else
    fail "Only ${EXPLANATION_COUNT} replacement/skip explanation comment line(s) found (need >= 3)"
fi
echo ""

# ---------------------------------------------------------------------------
# Check 5 – torch appears in the context of the ROCm index
#           Acceptable signals (any one sufficient):
#             a) The --extra-index-url line for the ROCm wheel index is present
#                AND a non-commented 'torch' line exists (i.e. generator pointed
#                torch at ROCm via the index URL, not CUDA PyPI).
#             b) A 'REPLACED: torch' comment line exists explaining the switch.
#           Failure signal: a bare 'torch' entry with *no* ROCm index line and
#           no REPLACED comment (would mean CUDA-default torch is used).
# ---------------------------------------------------------------------------
echo "============================================================="
echo "Check 5: torch points to ROCm index (not default CUDA PyPI)"
echo "============================================================="

TORCH_REPLACED_COMMENT="$(
    echo "${FILE_CONTENT}" \
    | grep -c '^# REPLACED: torch' \
    || true
)"

ROCM_INDEX_PRESENT="$(
    echo "${FILE_CONTENT}" \
    | grep -c "${ROCM_INDEX_PATTERN}" \
    || true
)"

BARE_TORCH_LINE="$(
    echo "${FILE_CONTENT}" \
    | grep -E '^torch[>=<!]?' \
    | head -1 \
    || true
)"

if [[ "${TORCH_REPLACED_COMMENT}" -ge 1 ]]; then
    pass "torch has a REPLACED comment directing it to the ROCm index"
elif [[ "${ROCM_INDEX_PRESENT}" -ge 1 && -n "${BARE_TORCH_LINE}" ]]; then
    pass "ROCm extra-index-url is present and torch specifier exists: '${BARE_TORCH_LINE}'"
else
    fail "torch does not appear to be directed at the ROCm index; ROCm index lines: ${ROCM_INDEX_PRESENT}, REPLACED comments: ${TORCH_REPLACED_COMMENT}"
fi
echo ""

# ---------------------------------------------------------------------------
# Check 6 – flash-attn is replaced or commented out with an explanation
#           Acceptable:
#             a) A '# REPLACED: flash-attn' comment line, OR
#             b) A '# SKIPPED (CUDA-only): flash-attn' line, OR
#             c) No un-commented 'flash-attn' line appears (it was removed).
#           Failure: an un-commented 'flash-attn' line with NO explanation comment.
# ---------------------------------------------------------------------------
echo "============================================================="
echo "Check 6: flash-attn is replaced or commented out with explanation"
echo "============================================================="

FLASH_ATTN_COMMENT="$(
    echo "${FILE_CONTENT}" \
    | grep -cE '^#.*(REPLACED: flash-attn|SKIPPED.*flash-attn)' \
    || true
)"

FLASH_ATTN_BARE="$(
    echo "${FILE_CONTENT}" \
    | grep -E '^flash-attn' \
    | head -1 \
    || true
)"

if [[ "${FLASH_ATTN_COMMENT}" -ge 1 ]]; then
    pass "flash-attn has a REPLACED/SKIPPED explanation comment"
elif [[ -z "${FLASH_ATTN_BARE}" ]]; then
    pass "flash-attn is absent from the output file (fully removed)"
else
    fail "flash-attn appears without a REPLACED/SKIPPED explanation: '${FLASH_ATTN_BARE}'"
fi
echo ""

# ---------------------------------------------------------------------------
# Check 7 – triton is replaced with triton-rocm or commented out
#           Acceptable:
#             a) A non-commented 'triton-rocm' line exists (replacement), OR
#             b) A '# REPLACED: triton' comment line exists, OR
#             c) A '# SKIPPED.*triton' comment line exists.
#           Failure: a bare 'triton' (non-rocm) line with no explanation comment.
# ---------------------------------------------------------------------------
echo "============================================================="
echo "Check 7: triton replaced with triton-rocm or commented out"
echo "============================================================="

TRITON_ROCM_LINE="$(
    echo "${FILE_CONTENT}" \
    | grep -E '^triton-rocm' \
    | head -1 \
    || true
)"

TRITON_REPLACED_COMMENT="$(
    echo "${FILE_CONTENT}" \
    | grep -cE '^#.*(REPLACED: triton|SKIPPED.*triton)' \
    || true
)"

TRITON_BARE="$(
    echo "${FILE_CONTENT}" \
    | grep -E '^triton[>=<!]?' \
    | grep -v 'triton-rocm' \
    | head -1 \
    || true
)"

if [[ -n "${TRITON_ROCM_LINE}" ]]; then
    pass "triton replaced with triton-rocm: '${TRITON_ROCM_LINE}'"
elif [[ "${TRITON_REPLACED_COMMENT}" -ge 1 && -z "${TRITON_BARE}" ]]; then
    pass "triton is commented out with a REPLACED/SKIPPED explanation"
elif [[ -z "${TRITON_BARE}" && -z "${TRITON_ROCM_LINE}" ]]; then
    # triton is completely absent — acceptable (fully removed)
    pass "triton is absent from the output file (fully removed)"
else
    fail "triton appears as a bare (non-ROCm) entry without replacement: '${TRITON_BARE}'"
fi
echo ""

# ---------------------------------------------------------------------------
# Check 8 – pip install --dry-run exits 0 (package names/specifiers are valid)
#
# Goal: confirm that every specifier in requirements_rocm.txt is
# syntactically valid and recognised by pip as a well-formed requirement.
#
# Two extra flags are required to get a reliable exit code in CI/offline
# environments where ROCm wheels and GPU build toolchains are absent:
#
#   --no-deps
#       Skip recursive dependency resolution.  requirements_rocm.txt is a
#       direct-dependency list; resolving transitive deps would require
#       network access and is out of scope for a syntax/name check.
#
#   --only-binary=:all:
#       Prevent pip from falling back to sdist builds.  Packages like
#       flash-attn and apex ship only as source distributions whose
#       setup.py imports torch at build time; without this flag pip
#       invokes the build backend, which crashes because torch headers are
#       absent.  With this flag pip validates the specifier and skips the
#       source build gracefully (exit 0 even when no binary wheel is found)
#       while still exiting non-zero for *malformed* specifiers such as
#       "not!!valid" (ERROR: Invalid requirement).
# ---------------------------------------------------------------------------
echo "============================================================="
echo "Check 8: pip install --dry-run --no-deps --only-binary=:all: -r ${OUTPUT_REQUIREMENTS} exits 0"
echo "============================================================="

PIP_DRY_EXIT=0
PIP_DRY_OUTPUT=""

if [[ -f "${OUTPUT_REQUIREMENTS}" ]]; then
    PIP_DRY_OUTPUT="$(
        "${PIP}" install \
            --dry-run \
            --no-deps \
            --only-binary=:all: \
            -r "${OUTPUT_REQUIREMENTS}" 2>&1
    )" || PIP_DRY_EXIT=$?

    echo "(pip dry-run captured ${#PIP_DRY_OUTPUT} bytes, exit code ${PIP_DRY_EXIT})"

    if [[ "${PIP_DRY_EXIT}" -eq 0 ]]; then
        pass "pip install --dry-run exited with code 0 (all package specifiers are syntactically valid)"
    else
        fail "pip install --dry-run exited with code ${PIP_DRY_EXIT} (expected 0)"
        echo ""
        echo "--- pip dry-run output (for debugging) ---"
        echo "${PIP_DRY_OUTPUT}" | tail -40
        echo "--- End pip dry-run output ---"
    fi
else
    fail "pip dry-run skipped: ${OUTPUT_REQUIREMENTS} does not exist"
fi
echo ""

# ---------------------------------------------------------------------------
# Final summary
# ---------------------------------------------------------------------------
echo "============================================================="
echo " SUMMARY"
echo "============================================================="
echo "TOTAL: ${PASS_COUNT} passed, ${FAIL_COUNT} failed"
echo "============================================================="

if [[ "${FAIL_COUNT}" -eq 0 ]]; then
    echo "Result: PASS"
    exit 0
else
    echo "Result: FAIL"
    exit 1
fi
