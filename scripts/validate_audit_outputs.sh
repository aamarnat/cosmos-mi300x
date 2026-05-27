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
#
# Design notes
# ────────────
# • set -euo pipefail is in effect for the top-level shell.
#   Inside check functions every grep / command that is allowed to return
#   non-zero is explicitly guarded with  "|| true"  so it does NOT trigger
#   the errexit trap.  No subcommand result is silently swallowed.
# • All output (PASS, FAIL, summaries) goes to stdout.
# • No arguments, no hardcoded paths, no actual installs.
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
# All output is to fd 1 (stdout).
# ---------------------------------------------------------------------------
_PASS=0
_FAIL=0

# Width of the check-name column for aligned output.
_COL=72

# pass LABEL
#   Print a [PASS] result line to stdout and increment the pass counter.
pass() {
    local label="$1"
    printf "  [PASS]  %-${_COL}s\n" "${label}"
    _PASS=$(( _PASS + 1 ))
}

# fail LABEL [DETAIL]
#   Print a [FAIL] result line to stdout and increment the fail counter.
#   If DETAIL is provided it is printed indented below the result line.
fail() {
    local label="$1"
    local detail="${2:-}"
    printf "  [FAIL]  %-${_COL}s\n" "${label}"
    if [[ -n "${detail}" ]]; then
        while IFS= read -r line; do
            printf "          %s\n" "${line}"
        done <<< "${detail}"
    fi
    _FAIL=$(( _FAIL + 1 ))
}

header() {
    echo ""
    echo "  ── $* ──"
}

# ---------------------------------------------------------------------------
# Pretty banner
# ---------------------------------------------------------------------------
echo "=================================================================="
echo "  validate_audit_outputs.sh"
echo "  Checking audit outputs in: ${DEPS_DIR}"
echo "=================================================================="

# ===========================================================================
# CHECK 1 — requirements_rocm.txt exists and is non-empty
# ===========================================================================
header "Check 1: requirements_rocm.txt exists and is non-empty"

_LABEL_1="deps/requirements_rocm.txt exists and is non-empty"
if [[ -f "${ROCM_REQ}" && -s "${ROCM_REQ}" ]]; then
    pass "${_LABEL_1}"
elif [[ ! -f "${ROCM_REQ}" ]]; then
    fail "${_LABEL_1}" "File not found: ${ROCM_REQ}"
else
    fail "${_LABEL_1}" "File is empty: ${ROCM_REQ}"
fi

# ===========================================================================
# CHECK 2 — No uncommented nvidia-* CUDA-only lines
# ===========================================================================
header "Check 2: No uncommented nvidia-* CUDA-only package lines"

_LABEL_2="No uncommented nvidia-* lines found in requirements_rocm.txt"
if [[ -f "${ROCM_REQ}" ]]; then
    # Lines whose first non-whitespace token starts with nvidia- are CUDA-only.
    # A leading '#' makes a line a comment (safe).  We match active lines only.
    bad_nvidia="$(grep -En '^[[:space:]]*nvidia-' "${ROCM_REQ}" || true)"
    if [[ -z "${bad_nvidia}" ]]; then
        pass "${_LABEL_2}"
    else
        fail "${_LABEL_2}" "$(echo "${bad_nvidia}" | head -20)"
    fi
else
    fail "${_LABEL_2}" "Skipped — ${ROCM_REQ} not found (see Check 1)"
fi

# ===========================================================================
# CHECK 3 — flash-attn and triton entries are handled
#
# A target entry is "handled" if ANY of the following holds:
#   (a) It does not appear as an active (non-commented) line at all.
#   (b) A recognised ROCm replacement (triton-rocm for triton) is active.
#   (c) The active line carries an inline  # SKIP  or  # BUILD:  annotation.
#   (d) The immediately preceding non-blank line is a  # BUILD:  comment
#       (the two-line SOURCE_BUILD pattern from generate_rocm_requirements.py).
# ===========================================================================
header "Check 3: flash-attn and triton entries replaced, annotated # SKIP or # BUILD"

_LABEL_3="All flash-attn / triton entries are replaced or annotated (# SKIP / # BUILD)"
if [[ -f "${ROCM_REQ}" ]]; then
    # Delegate to Python for PEP-503 name normalisation and look-behind logic.
    check3_result="$(python3 - "${ROCM_REQ}" <<'PYEOF'
import re, sys

req_file = sys.argv[1]

# PEP 503 canonical name normaliser
def norm(n):
    return re.sub(r'[-_.]+', '-', n).strip().lower()

# Packages to verify.
# Key   = canonical name to look for as an *active* line.
# Value = set of canonical replacement names whose presence means the
#         original has been dealt with.
TARGETS = {
    'flash-attn': set(),            # must be annotated or absent
    'triton':     {'triton-rocm'},  # triton-rocm in active lines → OK
}

with open(req_file, encoding='utf-8') as fh:
    lines = fh.readlines()

# Build the set of active (non-comment, non-option) package names.
active_pkgs = set()
for raw in lines:
    s = raw.strip()
    if not s or s.startswith('#') or s.startswith('-'):
        continue
    m = re.match(r'^([A-Za-z0-9][A-Za-z0-9._-]*)', s)
    if m:
        active_pkgs.add(norm(m.group(1)))

problems = []

for target_canon, replacements in TARGETS.items():
    # (b) A ROCm replacement is actively present → handled.
    if replacements & active_pkgs:
        continue

    # Walk lines looking for unhandled active occurrences of target_canon.
    prev_nonblank = ''   # last non-blank line (raw, stripped)
    for lineno, raw in enumerate(lines, 1):
        s = raw.strip()

        if not s:
            continue  # blank — preserve prev_nonblank unchanged

        if s.startswith('#') or s.startswith('-'):
            # (a) Commented / option line — not an active package entry.
            prev_nonblank = s
            continue

        m = re.match(r'^([A-Za-z0-9][A-Za-z0-9._-]*)', s)
        if not m:
            prev_nonblank = s
            continue

        if norm(m.group(1)) != target_canon:
            prev_nonblank = s
            continue

        # This is an active line whose package name matches the target.
        # (c) Inline SKIP or BUILD annotation?
        if re.search(r'#\s*(SKIP|BUILD:)', s, re.IGNORECASE):
            prev_nonblank = s
            continue

        # (d) Preceding non-blank line is a # BUILD: comment?
        if re.match(r'#\s*BUILD:', prev_nonblank, re.IGNORECASE):
            prev_nonblank = s
            continue

        # None of the above: unhandled bare active line.
        problems.append(f'  line {lineno}: {raw.rstrip()}')
        prev_nonblank = s

if problems:
    print('CHECK3_FAIL')
    for p in problems:
        print(p)
else:
    print('CHECK3_OK')
PYEOF
)"

    if echo "${check3_result}" | grep -q "^CHECK3_OK"; then
        pass "${_LABEL_3}"
    else
        fail "${_LABEL_3}" "$(echo "${check3_result}" | grep -v '^CHECK3_')"
    fi
else
    fail "${_LABEL_3}" "Skipped — ${ROCM_REQ} not found (see Check 1)"
fi

# ===========================================================================
# CHECK 4 — torch and torchvision reference ROCm versions or index URLs
#
# Pass if EITHER:
#   • An --extra-index-url containing 'rocm' is present in the file, OR
#   • Active torch/torchvision lines carry a +rocm version specifier.
# Additionally, at least one active (non-commented) line must reference
# each of torch and torchvision (or they must appear elsewhere in the file
# — a fully absent entry is acceptable only if the file uses a broad
# --extra-index-url that supersedes individual pinning).
# ===========================================================================
header "Check 4: torch and torchvision reference ROCm-compatible versions or index URLs"

_LABEL_4="torch and torchvision reference ROCm-compatible versions or index URLs"
if [[ -f "${ROCM_REQ}" ]]; then
    _check4_fail=0

    # Does the file declare a ROCm wheel index?
    rocm_index="$(grep -Ei -- '--extra-index-url[[:space:]]+https?://[^ ]*rocm' \
                  "${ROCM_REQ}" || true)"

    if [[ -z "${rocm_index}" ]]; then
        # Fallback: at least one torch/torchvision active line must carry +rocm.
        rocm_ver="$(grep -Ein '^[[:space:]]*(torch|torchvision)[^#]*\+rocm' \
                    "${ROCM_REQ}" || true)"
        if [[ -z "${rocm_ver}" ]]; then
            fail "${_LABEL_4}" \
                 "No --extra-index-url with 'rocm' in URL found, and no +rocm version" \
                 "specifier on any torch/torchvision line."
            _check4_fail=1
        fi
    fi

    # Even when the index URL is present, check that torch and torchvision
    # are not entirely absent from the file (a missing entry might mean the
    # generator forgot to include them).
    if [[ "${_check4_fail}" -eq 0 ]]; then
        for pkg in torch torchvision; do
            all_refs="$(grep -Ein "${pkg}" "${ROCM_REQ}" || true)"
            if [[ -z "${all_refs}" ]]; then
                fail "${_LABEL_4}" \
                     "'${pkg}' does not appear anywhere in ${ROCM_REQ}"
                _check4_fail=1
            fi
        done
    fi

    if [[ "${_check4_fail}" -eq 0 ]]; then
        pass "${_LABEL_4}"
    fi
else
    fail "${_LABEL_4}" "Skipped — ${ROCM_REQ} not found (see Check 1)"
fi

# ===========================================================================
# CHECK 5 — audit_notes.md exists and is non-empty
# ===========================================================================
header "Check 5: audit_notes.md exists and is non-empty"

_LABEL_5="deps/audit_notes.md exists and is non-empty"
if [[ -f "${AUDIT_MD}" && -s "${AUDIT_MD}" ]]; then
    pass "${_LABEL_5}"
elif [[ ! -f "${AUDIT_MD}" ]]; then
    fail "${_LABEL_5}" "File not found: ${AUDIT_MD}"
else
    fail "${_LABEL_5}" "File is empty: ${AUDIT_MD}"
fi

# ===========================================================================
# CHECK 6 — audit_notes.md contains the three required sections
# ===========================================================================
header "Check 6: audit_notes.md contains required sections"

if [[ -f "${AUDIT_MD}" ]]; then
    # Key   = human-readable section label (used in PASS/FAIL messages)
    # Value = literal string that must appear in audit_notes.md
    declare -A _SECTIONS=(
        ["Modified Packages"]="## Modified Packages"
        ["ROCm-Safe"]="## ROCm-Safe"
        ["Source Build"]="## Source Build"
    )
    for label in "Modified Packages" "ROCm-Safe" "Source Build"; do
        pattern="${_SECTIONS[${label}]}"
        _lbl="Section '${label}' present in audit_notes.md"
        if grep -qF "${pattern}" "${AUDIT_MD}"; then
            pass "${_lbl}"
        else
            fail "${_lbl}" "Pattern not found: '${pattern}'"
        fi
    done
else
    fail "Required sections present in audit_notes.md" \
         "Skipped — ${AUDIT_MD} not found (see Check 5)"
fi

# ===========================================================================
# CHECK 7 — requirements_rocm.txt is parseable as a pip requirements file
#
# Strategy: use packaging.requirements.Requirement (preferred) or a regex
# fallback if the 'packaging' library is absent.  We strip option lines
# (--extra-index-url …), blank lines, and comment lines, then attempt to
# parse each remaining line.  No network access, no installs.
# ===========================================================================
header "Check 7: requirements_rocm.txt is parseable as a pip requirements file"

_LABEL_7="deps/requirements_rocm.txt is parseable as a pip requirements file"
if [[ -f "${ROCM_REQ}" ]]; then
    parse_result="$(python3 - "${ROCM_REQ}" <<'PYEOF'
import re, sys

req_file = sys.argv[1]

USE_PACKAGING = False
try:
    from packaging.requirements import Requirement, InvalidRequirement
    USE_PACKAGING = True
except ImportError:
    pass

# Minimal regex for a valid requirement token when 'packaging' is absent.
_REQ_RE = re.compile(
    r'^[A-Za-z0-9]([A-Za-z0-9._-]*[A-Za-z0-9])?'
    r'(\s*[><=!~][^\s;#]*)?'
    r'(\s*;[^#]*)?'
    r'(\s*#.*)?$'
)

errors = []
fallback_warning = '' if USE_PACKAGING else \
    "WARNING: 'packaging' library not found; using regex fallback\n"

with open(req_file, encoding='utf-8') as fh:
    for lineno, raw in enumerate(fh, 1):
        line = raw.strip()
        # Skip blank lines, comment lines, pip option lines.
        if not line or line.startswith('#') or line.startswith('-'):
            continue
        if USE_PACKAGING:
            # Strip inline comment and environment marker before parsing.
            candidate = re.split(r'\s+#', line, maxsplit=1)[0].strip()
            candidate = re.split(r'\s*;', candidate, maxsplit=1)[0].strip()
            if not candidate:
                continue
            try:
                Requirement(candidate)
            except InvalidRequirement as exc:
                errors.append(f'  line {lineno}: {raw.rstrip()}')
                errors.append(f'    -> {exc}')
        else:
            if not _REQ_RE.match(line):
                errors.append(f'  line {lineno}: {raw.rstrip()}')

if errors:
    sys.stdout.write(fallback_warning + 'PARSE_FAIL\n')
    sys.stdout.write('\n'.join(errors) + '\n')
else:
    sys.stdout.write(fallback_warning + 'PARSE_OK\n')
PYEOF
)"

    # The first meaningful status token is either PARSE_OK or PARSE_FAIL.
    # A WARNING prefix (regex fallback) is stripped before the check so the
    # logic is uniform whether or not 'packaging' is installed.
    status_line="$(echo "${parse_result}" | grep -E '^PARSE_(OK|FAIL)' | head -1 || true)"
    warning_line="$(echo "${parse_result}" | grep '^WARNING:' | head -1 || true)"
    detail="$(echo "${parse_result}" | grep -v '^WARNING:' | grep -v '^PARSE_' || true)"

    if [[ "${status_line}" == "PARSE_OK" ]]; then
        if [[ -n "${warning_line}" ]]; then
            pass "${_LABEL_7} (regex fallback — install 'packaging' for full check)"
        else
            pass "${_LABEL_7}"
        fi
    elif [[ "${status_line}" == "PARSE_FAIL" ]]; then
        fail "${_LABEL_7}" "${detail}"
    else
        # python3 itself failed or produced unexpected output.
        fail "${_LABEL_7}" "Python parse script produced unexpected output:
${parse_result}"
    fi
else
    fail "${_LABEL_7}" "Skipped — ${ROCM_REQ} not found (see Check 1)"
fi

# ===========================================================================
# Final summary
# ===========================================================================
_TOTAL=$(( _PASS + _FAIL ))

echo ""
echo "=================================================================="
printf "  Results: %d/%d checks passed" "${_PASS}" "${_TOTAL}"
if [[ "${_FAIL}" -eq 0 ]]; then
    printf " — ✓  ALL CHECKS PASSED\n"
else
    printf " — ✗  %d CHECK(S) FAILED\n" "${_FAIL}"
fi
echo "=================================================================="
echo ""

if [[ "${_FAIL}" -gt 0 ]]; then
    exit 1
fi

exit 0
