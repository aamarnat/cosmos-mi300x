#!/usr/bin/env bash
set -euo pipefail

echo "verify_check_env.sh v1.0"

PYTHON="${PYTHON:-python3}"
TARGET_SCRIPT="${TARGET_SCRIPT:-./check_env.py}"

PASS_COUNT=0
FAIL_COUNT=0

pass() { echo "[PASS] $1"; (( PASS_COUNT++ )) || true; }
fail() { echo "[FAIL] $1"; (( FAIL_COUNT++ )) || true; }

# ── Step 1 — Syntax check ──────────────────────────────────────────────
echo ""
echo "== Step 1: Syntax check =="
if "$PYTHON" -m py_compile "$TARGET_SCRIPT" 2>/dev/null; then
    pass "Syntax check"
else
    fail "Syntax check"
fi

# ── Step 2 — Dry-run capture ───────────────────────────────────────────
echo ""
echo "== Step 2: Dry-run capture =="
DRY_RUN_EXIT=0
DRY_RUN_OUTPUT="$("$PYTHON" "$TARGET_SCRIPT" 2>&1)" || DRY_RUN_EXIT=$?
echo "(captured ${#DRY_RUN_OUTPUT} bytes, exit code ${DRY_RUN_EXIT})"

# ── Step 3 — Output keyword checks ────────────────────────────────────
echo ""
echo "== Step 3: Output keyword checks =="

check_keyword() {
    local label="$1"
    shift
    for pattern in "$@"; do
        if echo "$DRY_RUN_OUTPUT" | grep -qi "$pattern"; then
            pass "Keyword group: $label"
            return
        fi
    done
    fail "Keyword group: $label"
}

check_keyword "Python"              "Python"
check_keyword "torch/PyTorch"       "torch" "PyTorch"
check_keyword "GPU/device"          "GPU" "device"
check_keyword "ROCm/rocm"          "ROCm" "rocm"
check_keyword "driver/Driver"      "driver" "Driver"
check_keyword "smoke/elapsed/ms"   "smoke" "elapsed" "ms"

# ── Step 4 — Exit code validation ─────────────────────────────────────
echo ""
echo "== Step 4: Exit code validation =="
if [[ "$DRY_RUN_EXIT" -eq 0 ]]; then
    pass "Exit code 0 (GPU available)"
elif [[ "$DRY_RUN_EXIT" -eq 1 ]]; then
    if echo "$DRY_RUN_OUTPUT" | grep -q "CRITICAL"; then
        pass "Exit code 1 with CRITICAL message (GPU unavailable)"
    else
        fail "Exit code 1 but no CRITICAL message"
    fi
else
    fail "Exit code $DRY_RUN_EXIT (unexpected)"
fi

# ── Step 5 — Import audit ─────────────────────────────────────────────
echo ""
echo "== Step 5: Import audit =="

ALLOWED_MODULES="os|sys|subprocess|time|shutil|platform|re|torch|pathlib"
IMPORT_LINES="$(grep -E '^\s*(import|from)\s+' "$TARGET_SCRIPT" || true)"
BAD_IMPORTS=""

while IFS= read -r line; do
    [[ -z "$line" ]] && continue
    # Extract the module name (first token after import / from)
    mod="$(echo "$line" | sed -E 's/^\s*(import|from)\s+//' | awk '{print $1}' | tr -d ',')"
    # Strip sub-module (e.g. pathlib.Path -> pathlib)
    mod="${mod%%.*}"
    if ! echo "$mod" | grep -qxE "$ALLOWED_MODULES"; then
        BAD_IMPORTS="$BAD_IMPORTS $mod"
    fi
done <<< "$IMPORT_LINES"

if [[ -z "$BAD_IMPORTS" ]]; then
    pass "Import audit"
else
    fail "Import audit — offending import(s):$BAD_IMPORTS"
fi

# ── Step 6 — Line count ───────────────────────────────────────────────
echo ""
echo "== Step 6: Line count =="
LINE_COUNT="$(wc -l < "$TARGET_SCRIPT")"
LINE_COUNT="$(echo "$LINE_COUNT" | tr -d ' ')"
if [[ "$LINE_COUNT" -le 200 ]]; then
    pass "Line count ($LINE_COUNT <= 200)"
else
    fail "Line count ($LINE_COUNT > 200)"
fi

# ── Summary ───────────────────────────────────────────────────────────
echo ""
echo "TOTAL: $PASS_COUNT passed, $FAIL_COUNT failed"

if [[ "$FAIL_COUNT" -eq 0 ]]; then
    exit 0
else
    exit 1
fi
