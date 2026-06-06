#!/usr/bin/env bash
# validate_dockerfile_rocm.sh
# Validates Dockerfile.rocm against all required success criteria.
# Exits 0 only if every check passes; exits 1 if any check fails.
#
# Usage:  bash validate_dockerfile_rocm.sh
# The script locates Dockerfile.rocm relative to its own directory (repo root).

# Use -uo but NOT -e so that grep no-match (exit 1) never kills the script.
# We handle all error detection explicitly.
set -uo pipefail

# ---------------------------------------------------------------------------
# Counters & helpers
# ---------------------------------------------------------------------------
PASS=0
FAIL=0
ERRORS=()

pass() {
    echo "  [PASS] $1"
    PASS=$(( PASS + 1 ))
}

fail() {
    echo "  [FAIL] $1"
    FAIL=$(( FAIL + 1 ))
    ERRORS+=("$1")
}

section() { echo; echo "── $1 ──"; }

grep_q()  { echo "${CONTENT}" | grep -qE  "$@" 2>/dev/null; }
grep_qi() { echo "${CONTENT}" | grep -qiE "$@" 2>/dev/null; }
grep_o()  { echo "${CONTENT}" | grep -E   "$@" 2>/dev/null || true; }

# ---------------------------------------------------------------------------
# Locate Dockerfile.rocm (sibling to this script = repo root)
# ---------------------------------------------------------------------------
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
DOCKERFILE="${SCRIPT_DIR}/Dockerfile.rocm"

echo "============================================================"
echo "  Dockerfile.rocm Validation"
echo "  File : ${DOCKERFILE}"
echo "  Date : $(date '+%Y-%m-%d %H:%M:%S')"
echo "============================================================"

# ---------------------------------------------------------------------------
# CHECK 1 — File exists
# ---------------------------------------------------------------------------
section "1. File exists"
if [[ -f "${DOCKERFILE}" ]]; then
    pass "Dockerfile.rocm exists at repo root"
else
    fail "Dockerfile.rocm NOT found at: ${DOCKERFILE}"
    echo
    echo "FATAL: Cannot continue without the file. Aborting."
    echo "────────────────────────────────────────────────────────────"
    echo "  PASSED: ${PASS}  FAILED: ${FAIL}"
    echo "────────────────────────────────────────────────────────────"
    exit 1
fi

# Read content once for reuse
CONTENT="$(cat "${DOCKERFILE}")"

# ---------------------------------------------------------------------------
# CHECK 2 — Base image (exact image tag)
# ---------------------------------------------------------------------------
REQUIRED_IMAGE="rocm/pytorch:rocm6.2.3_ubuntu22.04_py3.10_pytorch_release_2.3.0"
section "2. Base image"
if grep_q "^FROM[[:space:]]+${REQUIRED_IMAGE}([[:space:]]|$)"; then
    pass "FROM line contains exactly '${REQUIRED_IMAGE}'"
else
    FOUND_FROM="$(grep_o "^FROM")"
    [[ -z "${FOUND_FROM}" ]] && FOUND_FROM="(no FROM line found)"
    fail "Base image mismatch. Expected 'FROM ${REQUIRED_IMAGE}'. Found: ${FOUND_FROM}"
fi

# ---------------------------------------------------------------------------
# CHECK 3 — Pip packages (all 9 required)
# ---------------------------------------------------------------------------
section "3. Pip packages (all 9 required)"
REQUIRED_PACKAGES=(
    "diffusers"
    "transformers"
    "accelerate"
    "safetensors"
    "einops"
    "opencv-python-headless"
    "imageio"
    "pillow"
    "matplotlib"
)
for pkg in "${REQUIRED_PACKAGES[@]}"; do
    # Match package name preceded by quote/space and followed by non-alpha (e.g. ==, [, "]", newline)
    if grep_qi "(\"${pkg}|'${pkg}|[[:space:]]${pkg})[^a-zA-Z]"; then
        pass "Package '${pkg}' is present"
    else
        fail "Package '${pkg}' is MISSING from pip install"
    fi
done

# ---------------------------------------------------------------------------
# CHECK 4 — Version pins (minimum version specifiers)
# ---------------------------------------------------------------------------
section "4. Version pins (minimum version specifiers)"

# diffusers>=0.33.0  (== pin of 0.33.x or higher satisfies >=0.33.0)
if grep_qi "diffusers(>=|==)0\.(3[3-9]|[4-9][0-9])\." || \
   grep_qi "diffusers(>=|==)[1-9][0-9]*\."; then
    pass "diffusers pinned to >=0.33.0"
else
    FOUND="$(echo "${CONTENT}" | grep -i diffusers 2>/dev/null || true)"
    [[ -z "${FOUND}" ]] && FOUND="(not found)"
    fail "diffusers version pin missing or below 0.33.0 (need >=0.33.0). Found: ${FOUND}"
fi

# transformers>=4.48.0
if grep_qi "transformers(>=|==)4\.(4[8-9]|[5-9][0-9])\." || \
   grep_qi "transformers(>=|==)[5-9][0-9]*\."; then
    pass "transformers pinned to >=4.48.0"
else
    FOUND="$(echo "${CONTENT}" | grep -i transformers 2>/dev/null || true)"
    [[ -z "${FOUND}" ]] && FOUND="(not found)"
    fail "transformers version pin missing or below 4.48.0 (need >=4.48.0). Found: ${FOUND}"
fi

# accelerate>=0.34.0
if grep_qi "accelerate(>=|==)0\.(3[4-9]|[4-9][0-9])\." || \
   grep_qi "accelerate(>=|==)[1-9][0-9]*\."; then
    pass "accelerate pinned to >=0.34.0"
else
    FOUND="$(echo "${CONTENT}" | grep -i accelerate 2>/dev/null || true)"
    [[ -z "${FOUND}" ]] && FOUND="(not found)"
    fail "accelerate version pin missing or below 0.34.0 (need >=0.34.0). Found: ${FOUND}"
fi

# ---------------------------------------------------------------------------
# CHECK 5 — ENV directives (all three required)
# ---------------------------------------------------------------------------
section "5. ENV directives"

# PYTORCH_HIP_ALLOC_CONF=expandable_segments:True
if grep_q "^ENV[[:space:]]+(PYTORCH_HIP_ALLOC_CONF=expandable_segments:True|PYTORCH_HIP_ALLOC_CONF expandable_segments:True)"; then
    pass "ENV PYTORCH_HIP_ALLOC_CONF=expandable_segments:True is set"
else
    fail "ENV PYTORCH_HIP_ALLOC_CONF=expandable_segments:True is MISSING or incorrectly set"
fi

# HSA_FORCE_FINE_GRAIN_PCIE=1
if grep_q "^ENV[[:space:]]+(HSA_FORCE_FINE_GRAIN_PCIE=1|HSA_FORCE_FINE_GRAIN_PCIE 1)"; then
    pass "ENV HSA_FORCE_FINE_GRAIN_PCIE=1 is set"
else
    fail "ENV HSA_FORCE_FINE_GRAIN_PCIE=1 is MISSING or incorrectly set"
fi

# HIP_VISIBLE_DEVICES=0
if grep_q "^ENV[[:space:]]+(HIP_VISIBLE_DEVICES=0|HIP_VISIBLE_DEVICES 0)"; then
    pass "ENV HIP_VISIBLE_DEVICES=0 is set"
else
    fail "ENV HIP_VISIBLE_DEVICES=0 is MISSING or incorrectly set"
fi

# ---------------------------------------------------------------------------
# CHECK 6 — WORKDIR /workspace
# ---------------------------------------------------------------------------
section "6. WORKDIR /workspace"
if grep_q "^WORKDIR[[:space:]]+/workspace[[:space:]]*$"; then
    pass "WORKDIR /workspace is set"
else
    FOUND="$(grep_o "^WORKDIR")"
    [[ -z "${FOUND}" ]] && FOUND="(no WORKDIR found)"
    fail "WORKDIR /workspace is MISSING or incorrect. Found: ${FOUND}"
fi

# ---------------------------------------------------------------------------
# CHECK 7 — COPY scripts/ → /workspace/scripts/
# ---------------------------------------------------------------------------
section "7. COPY scripts/ into /workspace/scripts/"
if grep_q "^COPY[[:space:]]+scripts/[[:space:]]+/workspace/scripts/"; then
    pass "COPY scripts/ /workspace/scripts/ directive is present"
else
    FOUND="$(grep_o "^COPY")"
    [[ -z "${FOUND}" ]] && FOUND="(no COPY lines found)"
    fail "COPY scripts/ /workspace/scripts/ is MISSING. Existing COPY lines: ${FOUND}"
fi

# ---------------------------------------------------------------------------
# CHECK 8 — No CMD or ENTRYPOINT directives
# ---------------------------------------------------------------------------
section "8. No CMD / ENTRYPOINT directives"
CMD_LINES="$(echo "${CONTENT}" | grep -cE "^(CMD|ENTRYPOINT)[[:space:]]" 2>/dev/null || true)"
CMD_LINES="${CMD_LINES:-0}"
if [[ "${CMD_LINES}" -eq 0 ]]; then
    pass "No CMD or ENTRYPOINT directives found (correct — runtime command set at 'docker run')"
else
    FOUND="$(grep_o "^(CMD|ENTRYPOINT)[[:space:]]")"
    fail "File MUST NOT contain CMD/ENTRYPOINT. Found ${CMD_LINES} occurrence(s): ${FOUND}"
fi

# ---------------------------------------------------------------------------
# CHECK 9 — Syntax / structural validation
# ---------------------------------------------------------------------------
section "9. Dockerfile syntax / structural validation"

SYNTAX_OK=true
SYNTAX_ERRORS=()

# 9a. All non-blank, non-comment lines must either:
#     (a) start with a known Dockerfile directive, OR
#     (b) be indented continuation lines (lines beginning with whitespace are
#         valid shell argument continuations inside multi-line RUN/COPY blocks).
KNOWN_DIR_RE="^[[:space:]]*(FROM|RUN|CMD|LABEL|EXPOSE|ENV|ADD|COPY|ENTRYPOINT|VOLUME|USER|WORKDIR|ARG|ONBUILD|STOPSIGNAL|HEALTHCHECK|SHELL|#)"
CONTINUATION_RE="^[[:space:]]+"
INVALID_LINES="$(echo "${CONTENT}" | \
    grep -vE "^[[:space:]]*$" | \
    grep -vE "${KNOWN_DIR_RE}" | \
    grep -vE "${CONTINUATION_RE}" \
    2>/dev/null || true)"
if [[ -n "${INVALID_LINES}" ]]; then
    SYNTAX_OK=false
    # Limit output to first 3 offending lines to keep output readable
    TRIMMED="$(echo "${INVALID_LINES}" | head -3)"
    SYNTAX_ERRORS+=("Unknown/invalid Dockerfile directive lines: ${TRIMMED}")
fi

# 9b. Unclosed double-quote check (per non-continuation line)
while IFS= read -r line; do
    # Skip blank lines and comments
    [[ -z "${line}" || "${line}" =~ ^[[:space:]]*# ]] && continue
    # Count " characters
    dq_count="$(echo "${line}" | tr -cd '"' | wc -c)"
    dq_count="${dq_count// /}"
    remainder=$(( dq_count % 2 ))
    if [[ "${remainder}" -ne 0 ]]; then
        # Allow multi-line continuation — line ends with backslash
        if [[ ! "${line}" =~ \\[[:space:]]*$ ]]; then
            SYNTAX_OK=false
            SYNTAX_ERRORS+=("Possible unclosed double-quote on line: ${line}")
        fi
    fi
done <<< "${CONTENT}"

# 9c. Unclosed single-quote check (per non-continuation line)
while IFS= read -r line; do
    [[ -z "${line}" || "${line}" =~ ^[[:space:]]*# ]] && continue
    sq_count="$(echo "${line}" | tr -cd "'" | wc -c)"
    sq_count="${sq_count// /}"
    remainder=$(( sq_count % 2 ))
    if [[ "${remainder}" -ne 0 ]]; then
        if [[ ! "${line}" =~ \\[[:space:]]*$ ]]; then
            SYNTAX_OK=false
            SYNTAX_ERRORS+=("Possible unclosed single-quote on line: ${line}")
        fi
    fi
done <<< "${CONTENT}"

# 9d. Verify at least one FROM directive exists
FROM_COUNT="$(echo "${CONTENT}" | grep -cE "^FROM[[:space:]]" 2>/dev/null || true)"
FROM_COUNT="${FROM_COUNT:-0}"
if [[ "${FROM_COUNT}" -lt 1 ]]; then
    SYNTAX_OK=false
    SYNTAX_ERRORS+=("No FROM directive found — invalid Dockerfile")
fi

# 9e. FROM must be the first non-blank, non-comment directive
FIRST_DIRECTIVE="$(echo "${CONTENT}" | grep -vE "^[[:space:]]*$" | grep -vE "^[[:space:]]*#" | head -1 2>/dev/null || true)"
if [[ -n "${FIRST_DIRECTIVE}" && ! "${FIRST_DIRECTIVE}" =~ ^FROM[[:space:]] ]]; then
    SYNTAX_OK=false
    SYNTAX_ERRORS+=("First non-comment directive is not FROM. Found: ${FIRST_DIRECTIVE}")
fi

# 9f. Best-effort: use docker build --check (BuildKit >=0.12) or hadolint if available
if docker build --help 2>&1 | grep -q -- '--check'; then
    echo "  [INFO] 'docker build --check' is available — running parse dry-run ..."
    BUILD_OUT="$(docker build --check -f "${DOCKERFILE}" "${SCRIPT_DIR}" 2>&1)" && BUILD_RC=0 || BUILD_RC=$?
    if [[ ${BUILD_RC} -ne 0 ]]; then
        SYNTAX_OK=false
        SYNTAX_ERRORS+=("docker build --check failed (exit ${BUILD_RC}): ${BUILD_OUT}")
    else
        echo "  [INFO] docker build --check: OK"
    fi
elif command -v hadolint &>/dev/null; then
    echo "  [INFO] hadolint found — running lint check ..."
    HADOLINT_OUT="$(hadolint "${DOCKERFILE}" 2>&1)" && HADOLINT_RC=0 || HADOLINT_RC=$?
    if [[ ${HADOLINT_RC} -ne 0 ]]; then
        SYNTAX_OK=false
        SYNTAX_ERRORS+=("hadolint reported issues: ${HADOLINT_OUT}")
    else
        echo "  [INFO] hadolint: OK"
    fi
else
    echo "  [INFO] Neither 'docker build --check' nor 'hadolint' available."
    echo "  [INFO] Relying on structural grep-based checks (9a–9e) only."
fi

if ${SYNTAX_OK}; then
    pass "Dockerfile syntax is valid (structural checks all passed)"
else
    for err in "${SYNTAX_ERRORS[@]}"; do
        fail "Syntax issue — ${err}"
    done
fi

# ---------------------------------------------------------------------------
# Final summary
# ---------------------------------------------------------------------------
TOTAL=$(( PASS + FAIL ))
echo
echo "============================================================"
echo "  VALIDATION SUMMARY"
echo "============================================================"
if [[ ${FAIL} -eq 0 ]]; then
    echo "  ✅  ALL ${PASS} checks PASSED"
    echo "============================================================"
    exit 0
else
    echo "  ❌  ${FAIL} of ${TOTAL} checks FAILED  (${PASS} passed)"
    echo
    echo "  Failed checks:"
    for err in "${ERRORS[@]}"; do
        echo "    • ${err}"
    done
    echo "============================================================"
    exit 1
fi
