#!/usr/bin/env bash
# =============================================================================
# validate_audit_outputs.sh
#
# Verifies that deps/requirements_rocm.txt and deps/audit_notes.md satisfy
# all ROCm audit success criteria.
#
# Usage : scripts/validate_audit_outputs.sh
# Arguments : none
# Exit codes: 0 — all checks passed
#             1 — one or more checks failed
# =============================================================================

set -euo pipefail

# ---------------------------------------------------------------------------
# Resolve paths relative to this script — no hardcoded absolutes.
# ---------------------------------------------------------------------------
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
DEPS_DIR="${DEPS_DIR:-${REPO_ROOT}/deps}"

ROCM_REQ="${DEPS_DIR}/requirements_rocm.txt"
AUDIT_MD="${DEPS_DIR}/audit_notes.md"

# ---------------------------------------------------------------------------
# Reporting helpers
# ---------------------------------------------------------------------------
_PASS=0
_FAIL=0

# Width of the check-name column for aligned output.
_COL=70

pass() {
    local label="$1"
    printf "  [PASS]  %-${_COL}s\n" "${label}"
    (( _PASS++ )) || true
}

fail() {
    local label="$1"
    local detail="${2:-}"
    printf "  [FAIL]  %-${_COL}s\n" "${label}"
    if [[ -n "${detail}" ]]; then
        # Indent detail lines for readability.
        while IFS= read -r line; do
            printf "          %s\n" "${line}"
        done <<< "${detail}"
    fi
    (( _FAIL++ )) || true
}

header() {
    echo ""
    echo "  ── $* ──"
}

# ---------------------------------------------------------------------------
# Pretty banner
# ---------------------------------------------------------------------------
echo "=============================================================="
echo "  validate_audit_outputs.sh"
echo "  Checking audit outputs in: ${DEPS_DIR}"
echo "=============================================================="

# ===========================================================================
# CHECK 1 — requirements_rocm.txt exists and is non-empty
# ===========================================================================
header "Check 1: requirements_rocm.txt exists and is non-empty"

if [[ -f "${ROCM_REQ}" && -s "${ROCM_REQ}" ]]; then
    pass "deps/requirements_rocm.txt exists and is non-empty"
else
    if [[ ! -f "${ROCM_REQ}" ]]; then
        fail "deps/requirements_rocm.txt exists and is non-empty" \
             "File not found: ${ROCM_REQ}"
    else
        fail "deps/requirements_rocm.txt exists and is non-empty" \
             "File is empty: ${ROCM_REQ}"
    fi
fi

# ===========================================================================
# CHECK 2 — No uncommented nvidia-* CUDA-only lines
# ===========================================================================
header "Check 2: No uncommented nvidia-* CUDA-only package lines"

# An "uncommented nvidia-*" line is one where nvidia- appears as the start of
# a package name (not inside a comment).  We look for lines whose first
# non-whitespace content is 'nvidia-' (i.e. not prefixed by '#').
if [[ -f "${ROCM_REQ}" ]]; then
    # Matches lines that are not comments and start with nvidia-
    bad_nvidia=$(grep -En '^[[:space:]]*nvidia-' "${ROCM_REQ}" || true)
    if [[ -z "${bad_nvidia}" ]]; then
        pass "No uncommented nvidia-* lines found"
    else
        fail "No uncommented nvidia-* lines found" \
             "$(echo "${bad_nvidia}" | head -20)"
    fi
else
    fail "No uncommented nvidia-* lines found" \
         "Skipped — ${ROCM_REQ} not found (see Check 1)"
fi

# ===========================================================================
# CHECK 3 — flash-attn and triton entries are handled (replaced, SKIP, or BUILD)
# ===========================================================================
header "Check 3: flash-attn and triton entries replaced, annotated # SKIP or # BUILD"

if [[ -f "${ROCM_REQ}" ]]; then
    # Use Python to inspect the file with awareness of the two-line SOURCE_BUILD
    # pattern emitted by generate_rocm_requirements.py:
    #
    #   # BUILD: <instructions>      <- preceding comment line
    #   flash-attn>=2.5.0            <- bare package line (still annotated)
    #
    # A package is considered "handled" if ANY of the following is true:
    #   (a) Its line is fully commented out (starts with #).
    #   (b) The line contains an inline # SKIP or # BUILD: annotation.
    #   (c) The immediately preceding non-blank line is a # BUILD: comment.
    #   (d) The package name does not appear as an active (non-commented) line
    #       at all — meaning it was renamed to a ROCm equivalent (e.g. triton
    #       → triton-rocm) and the original name is absent.
    #
    # For 'triton' specifically, an active line for 'triton-rocm' is a valid
    # replacement and the original 'triton' bare name must NOT appear active.
    check3_result=$(python3 - "${ROCM_REQ}" <<'PYEOF'
import re
import sys

req_file = sys.argv[1]

# Canonical name normaliser (PEP 503)
def norm(name: str) -> str:
    return re.sub(r'[-_.]+', '-', name).strip().lower()

# Packages we need to verify are handled.
# Key = canonical name we search for; value = set of canonical names that
# count as "replaced by ROCm equivalent" (presence of the replacement means
# the original has been dealt with).
TARGETS = {
    'flash-attn':  set(),          # must be annotated or absent
    'triton':      {'triton-rocm'}, # replaced → triton-rocm is acceptable
}

with open(req_file, encoding='utf-8') as fh:
    lines = fh.readlines()

# Determine which replacement packages are actively present (not commented).
active_packages = set()
for raw in lines:
    line = raw.strip()
    if not line or line.startswith('#') or line.startswith('-'):
        continue
    m = re.match(r'^([A-Za-z0-9][A-Za-z0-9._-]*)', line)
    if m:
        active_packages.add(norm(m.group(1)))

problems = []

for target_canon, replacements in TARGETS.items():
    # Check 1: if a valid ROCm replacement is actively present, this target is handled.
    if replacements & active_packages:
        continue  # replaced — all good

    # Collect every active (non-commented) line that matches this target name.
    # We use norm() on the parsed package name so flash_attn, flash.attn, flash-attn
    # all map to the same canonical form.
    prev_line = ''  # track the last non-blank line (for # BUILD: look-behind)
    for lineno, raw in enumerate(lines, 1):
        line = raw.strip()
        if not line:
            continue  # blank — don't update prev_line so we look further back

        # Is this line a comment?
        if line.startswith('#'):
            prev_line = line
            continue

        # Is this an option line?
        if line.startswith('-'):
            prev_line = line
            continue

        # Parse the package name from this active line.
        m = re.match(r'^([A-Za-z0-9][A-Za-z0-9._-]*)', line)
        if not m:
            prev_line = line
            continue

        pkg_canon = norm(m.group(1))
        if pkg_canon != target_canon:
            prev_line = line
            continue

        # This is an active line for our target package.
        # Check if it has an inline SKIP or BUILD annotation.
        if re.search(r'#\s*(SKIP|BUILD:)', line, re.IGNORECASE):
            prev_line = line
            continue  # inline annotation — handled

        # Check if the immediately preceding non-blank line is a # BUILD: comment.
        if re.match(r'#\s*BUILD:', prev_line, re.IGNORECASE):
            prev_line = line
            continue  # preceding BUILD comment — handled

        # None of the above — this is an unhandled bare active line.
        problems.append(f'  line {lineno}: {raw.rstrip()}')
        prev_line = line

if problems:
    print('CHECK3_FAIL')
    for p in problems:
        print(p)
else:
    print('CHECK3_OK')
PYEOF
    )

    if echo "${check3_result}" | grep -q "^CHECK3_OK"; then
        pass "All flash-attn and triton entries are replaced or annotated (# SKIP / # BUILD)"
    else
        fail "All flash-attn and triton entries are replaced or annotated (# SKIP / # BUILD)" \
             "$(echo "${check3_result}" | grep -v '^CHECK3_')"
    fi
else
    fail "flash-attn/triton check" \
         "Skipped — ${ROCM_REQ} not found (see Check 1)"
fi

# ===========================================================================
# CHECK 4 — torch and torchvision reference ROCm versions or index URLs
# ===========================================================================
header "Check 4: torch and torchvision reference ROCm-compatible versions or index URLs"

if [[ -f "${ROCM_REQ}" ]]; then
    check4_ok=true

    # The file must contain at least one --extra-index-url or --index-url
    # pointing to a ROCm PyTorch wheel host.
    rocm_index_present=$(grep -Ei -- '--extra-index-url[[:space:]]+https?://[^ ]*rocm' \
                         "${ROCM_REQ}" || true)
    if [[ -z "${rocm_index_present}" ]]; then
        # Acceptable alternative: torch/torchvision lines carry a +rocm tag
        # (e.g. torch==2.3.0+rocm6.1)
        rocm_ver_torch=$(grep -Ein '^[[:space:]]*torch[>=<! ]*.*\+rocm' \
                         "${ROCM_REQ}" || true)
        if [[ -z "${rocm_ver_torch}" ]]; then
            fail "torch/torchvision reference ROCm index URL or +rocm version" \
                 "No --extra-index-url with 'rocm' in URL found, and no +rocm version specifier on torch/torchvision lines."
            check4_ok=false
        fi
    fi

    # Ensure torch and torchvision themselves are not fully commented out
    # (they must appear as active — either as a package line or via the index).
    for pkg in torch torchvision; do
        # Active line = not starting with '#'
        active=$(grep -Ein "^[[:space:]]*${pkg}[[:space:]]*([><=!~#;]|$)" \
                 "${ROCM_REQ}" 2>/dev/null | \
                 grep -v '^[[:space:]]*#' || true)
        if [[ -z "${active}" ]]; then
            # It might be commented/skipped intentionally; warn only if it
            # doesn't appear at all (could be a totally absent entry).
            all_refs=$(grep -Ein "${pkg}" "${ROCM_REQ}" || true)
            if [[ -z "${all_refs}" ]]; then
                fail "torch/torchvision reference ROCm-compatible version or index" \
                     "'${pkg}' not found anywhere in ${ROCM_REQ}"
                check4_ok=false
            fi
            # If it appears only in comments that's still a hint the file was
            # generated with ROCM_REPLACE logic; we don't fail here further.
        fi
    done

    if ${check4_ok}; then
        pass "torch and torchvision reference ROCm-compatible versions or index URLs"
    fi
else
    fail "torch/torchvision ROCm check" \
         "Skipped — ${ROCM_REQ} not found (see Check 1)"
fi

# ===========================================================================
# CHECK 5 — audit_notes.md exists and is non-empty
# ===========================================================================
header "Check 5: audit_notes.md exists and is non-empty"

if [[ -f "${AUDIT_MD}" && -s "${AUDIT_MD}" ]]; then
    pass "deps/audit_notes.md exists and is non-empty"
else
    if [[ ! -f "${AUDIT_MD}" ]]; then
        fail "deps/audit_notes.md exists and is non-empty" \
             "File not found: ${AUDIT_MD}"
    else
        fail "deps/audit_notes.md exists and is non-empty" \
             "File is empty: ${AUDIT_MD}"
    fi
fi

# ===========================================================================
# CHECK 6 — audit_notes.md contains required sections
# ===========================================================================
header "Check 6: audit_notes.md contains required sections"

# Expected Markdown headings (generated by generate_audit_notes.py):
#   ## Modified Packages
#   ## ROCm-Safe Packages   (matched as 'ROCm-Safe' per spec)
#   ## Source Build Required (matched as 'Source Build' per spec)
declare -A REQUIRED_SECTIONS=(
    ["Modified Packages"]="## Modified Packages"
    ["ROCm-Safe"]="## ROCm-Safe"
    ["Source Build"]="## Source Build"
)

if [[ -f "${AUDIT_MD}" ]]; then
    check6_ok=true
    for label in "Modified Packages" "ROCm-Safe" "Source Build"; do
        pattern="${REQUIRED_SECTIONS[${label}]}"
        if grep -qF "${pattern}" "${AUDIT_MD}"; then
            pass "Section '${label}' present in audit_notes.md"
        else
            fail "Section '${label}' present in audit_notes.md" \
                 "Pattern not found: '${pattern}'"
            check6_ok=false
        fi
    done
else
    fail "Required sections in audit_notes.md" \
         "Skipped — ${AUDIT_MD} not found (see Check 5)"
fi

# ===========================================================================
# CHECK 7 — requirements_rocm.txt is parseable as a pip requirements file
# ===========================================================================
header "Check 7: requirements_rocm.txt is parseable as a pip requirements file"

if [[ -f "${ROCM_REQ}" ]]; then
    # Strategy: use a lightweight Python parse via pip's internal parser
    # (packaging.requirements).  We strip options lines (--extra-index-url etc.)
    # and comment/blank lines, then attempt to parse each remaining line.
    # This validates syntax without touching the network or installing anything.
    parse_result=$(python3 - "${ROCM_REQ}" <<'PYEOF'
import sys
import re

req_file = sys.argv[1]

try:
    from packaging.requirements import Requirement, InvalidRequirement
except ImportError:
    # packaging not available — fall back to a minimal regex check
    print("WARNING: 'packaging' library not found; using regex fallback")
    _REQ_RE = re.compile(
        r'^[A-Za-z0-9]([A-Za-z0-9._-]*[A-Za-z0-9])?'
        r'(\s*[><=!~][^\s;#]*)?'
        r'(\s*;[^#]*)?'
        r'(\s*#.*)?$'
    )
    errors = []
    with open(req_file, encoding="utf-8") as fh:
        for lineno, raw in enumerate(fh, 1):
            line = raw.strip()
            if not line or line.startswith("#") or line.startswith("-"):
                continue
            if not _REQ_RE.match(line):
                errors.append(f"  line {lineno}: {raw.rstrip()}")
    if errors:
        print("PARSE_FAIL")
        for e in errors:
            print(e)
    else:
        print("PARSE_OK")
    sys.exit(0)

errors = []
with open(req_file, encoding="utf-8") as fh:
    for lineno, raw in enumerate(fh, 1):
        line = raw.strip()
        # Skip blank lines, comment lines, and pip options (- prefixed)
        if not line or line.startswith("#") or line.startswith("-"):
            continue
        # Strip inline comment before parsing
        line_no_comment = re.split(r'\s+#', line, maxsplit=1)[0].strip()
        # Strip environment markers for parsing purposes
        line_no_marker = re.split(r'\s*;', line_no_comment, maxsplit=1)[0].strip()
        if not line_no_marker:
            continue
        try:
            Requirement(line_no_marker)
        except InvalidRequirement as exc:
            errors.append(f"  line {lineno}: {raw.rstrip()}")
            errors.append(f"    -> {exc}")

if errors:
    print("PARSE_FAIL")
    for e in errors:
        print(e)
else:
    print("PARSE_OK")
PYEOF
    )

    if echo "${parse_result}" | grep -q "^PARSE_OK"; then
        pass "deps/requirements_rocm.txt is parseable as a pip requirements file"
    elif echo "${parse_result}" | grep -q "^WARNING:"; then
        # Regex fallback still ran to completion
        if echo "${parse_result}" | grep -q "^PARSE_OK"; then
            pass "deps/requirements_rocm.txt is parseable (regex fallback — install 'packaging' for full check)"
        else
            fail "deps/requirements_rocm.txt is parseable as a pip requirements file" \
                 "$(echo "${parse_result}" | grep -v '^WARNING')"
        fi
    else
        fail "deps/requirements_rocm.txt is parseable as a pip requirements file" \
             "${parse_result}"
    fi
else
    fail "deps/requirements_rocm.txt parse check" \
         "Skipped — ${ROCM_REQ} not found (see Check 1)"
fi

# ===========================================================================
# Final summary
# ===========================================================================
TOTAL=$(( _PASS + _FAIL ))

echo ""
echo "=============================================================="
printf "  Results: %d/%d checks passed" "${_PASS}" "${TOTAL}"
if [[ ${_FAIL} -eq 0 ]]; then
    printf "  ✓  ALL CHECKS PASSED\n"
else
    printf "  ✗  %d CHECK(S) FAILED\n" "${_FAIL}"
fi
echo "=============================================================="
echo ""

if [[ ${_FAIL} -gt 0 ]]; then
    exit 1
fi

exit 0
