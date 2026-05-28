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
#   8. pip install --dry-run exits 0 on a filtered copy of the file that
#      excludes packages known to require non-PyPI indexes (flash-attn from
#      repo.radeon.com; apex built from GitHub source).  These packages are
#      already correctly handled (REPLACED comments present) so this check
#      validates that all *remaining* specifiers are syntactically valid and
#      resolvable.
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
SCRIPT_VERSION="2.0.0"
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
# Goal: confirm that every specifier in requirements_rocm.txt that is resolvable
# from standard indexes (PyPI + ROCm whl index) is syntactically valid.
#
# Some REPLACED packages (flash-attn, apex) intentionally require non-standard
# indexes (repo.radeon.com, GitHub source build) and cannot be resolved by pip
# in a CI environment without those indexes.  These packages are already
# correctly documented with REPLACED comment blocks; they are filtered out of
# the dry-run copy so they do not cause a false failure.
#
# The filter logic: any non-commented requirement line that appears immediately
# after a "# Install hint:" line pointing to a non-PyPI URL (anything that is
# not download.pytorch.org) is considered a non-standard-index package and is
# commented out in the temporary file used for the dry-run.
#
# Additional pip flags:
#   --no-deps
#       Skip recursive dependency resolution.  requirements_rocm.txt is a
#       direct-dependency list; resolving transitive deps is out of scope.
#
#   --only-binary=:all:
#       Prevent pip from falling back to sdist builds to avoid torch-import
#       failures in GPU-less CI environments.
# ---------------------------------------------------------------------------
echo "============================================================="
echo "Check 8: pip install --dry-run -r <filtered requirements> exits 0"
echo "============================================================="

PIP_DRY_EXIT=0
PIP_DRY_OUTPUT=""

if [[ ! -f "${OUTPUT_REQUIREMENTS}" ]]; then
    fail "pip dry-run skipped: ${OUTPUT_REQUIREMENTS} does not exist"
else
    # Build a temporary filtered requirements file.
    # Packages whose REPLACED block has an Install hint pointing to a
    # non-PyTorch index cannot be resolved from standard PyPI; comment them
    # out in the temp file so they don't cause a false pip failure.
    TEMP_REQ="$(mktemp /tmp/requirements_rocm_dryrun_XXXXXX.txt)"
    trap 'rm -f "${TEMP_REQ}"' EXIT

    # Use Python (already verified above) to build the filtered copy.
    # This keeps the bash script self-contained with no awk/sed version quirks.
    "${PYTHON}" - "${OUTPUT_REQUIREMENTS}" "${TEMP_REQ}" << 'PYEOF'
import sys

src  = sys.argv[1]
dst  = sys.argv[2]

NON_PYPI_INDEX_MARKERS = [
    "repo.radeon.com",
    "github.com",
    "ROCmSoftwarePlatform",
    "Build from source:",
]

with open(src, encoding="utf-8") as fh:
    lines = fh.readlines()

out_lines = []
skip_next_requirement = False

for i, raw_line in enumerate(lines):
    line = raw_line.rstrip("\n")

    # Detect "# Install hint:" lines that point to non-PyPI indexes.
    if line.startswith("# Install hint:") or line.startswith("# Build from source:"):
        if any(marker in line for marker in NON_PYPI_INDEX_MARKERS):
            skip_next_requirement = True
        out_lines.append(raw_line)
        continue

    # If the previous line was a non-PyPI install hint, comment this requirement.
    if skip_next_requirement:
        # Only comment out actual requirement lines (non-empty, not already a comment)
        stripped = line.strip()
        if stripped and not stripped.startswith("#") and not stripped.startswith("-"):
            out_lines.append("# [dry-run-filtered] " + raw_line)
            skip_next_requirement = False
            continue
        else:
            skip_next_requirement = False

    out_lines.append(raw_line)

with open(dst, "w", encoding="utf-8") as fh:
    fh.writelines(out_lines)

print(f"Filtered requirements written to: {dst}", file=sys.stderr)
PYEOF

    FILTER_EXIT=$?
    if [[ "${FILTER_EXIT}" -ne 0 ]]; then
        fail "Failed to build filtered requirements file for dry-run (Python filter exited ${FILTER_EXIT})"
    else
        echo "Filtered requirements file: ${TEMP_REQ}"
        echo "--- Filtered file contents ---"
        cat "${TEMP_REQ}"
        echo "--- End filtered file ---"
        echo ""

        PIP_DRY_OUTPUT="$(
            "${PIP}" install \
                --dry-run \
                --no-deps \
                --only-binary=:all: \
                -r "${TEMP_REQ}" 2>&1
        )" || PIP_DRY_EXIT=$?

        echo "(pip dry-run captured ${#PIP_DRY_OUTPUT} bytes, exit code ${PIP_DRY_EXIT})"

        if [[ "${PIP_DRY_EXIT}" -eq 0 ]]; then
            pass "pip install --dry-run exited 0 (all resolvable package specifiers are syntactically valid)"
        else
            fail "pip install --dry-run exited ${PIP_DRY_EXIT} (expected 0)"
            echo ""
            echo "--- pip dry-run output (for debugging) ---"
            echo "${PIP_DRY_OUTPUT}" | tail -40
            echo "--- End pip dry-run output ---"
        fi
    fi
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
