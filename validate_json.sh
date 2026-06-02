#!/usr/bin/env bash
# validate_json.sh — validates cosmos_benchmark_results.json and all expected
# output artifacts (.md report, .mp4 videos, .png frames).

set -uo pipefail

JSON_FILE="cosmos_benchmark_results.json"
OVERALL_FAILED=0

# ── 1. Existence and non-zero size of the JSON file ───────────────────────────
if [ ! -f "$JSON_FILE" ]; then
    echo "JSON VALIDATION FAILED: $JSON_FILE does not exist"
    exit 1
fi

if [ ! -s "$JSON_FILE" ]; then
    echo "JSON VALIDATION FAILED: $JSON_FILE is empty (zero size)"
    exit 1
fi

echo "File check passed: $JSON_FILE exists and is non-zero size"

# ── 2. Parse with python3 json.load() and validate meaningful data ─────────────
# stderr from python flows directly to the terminal; only stdout is captured.
PYTHON_OUTPUT=$(python3 - <<'PYEOF'
import json, sys

try:
    with open("cosmos_benchmark_results.json") as fh:
        d = json.load(fh)
except json.JSONDecodeError as exc:
    print(f"JSON parse error: {exc}", file=sys.stderr)
    sys.exit(1)
except OSError as exc:
    print(f"File error: {exc}", file=sys.stderr)
    sys.exit(1)

# ── 3. Meaningful data check — dict must have at least one key ─────────────────
if not d:
    print("ERROR: loaded dict is empty — no keys found", file=sys.stderr)
    sys.exit(1)

print("JSON valid, keys:", list(d.keys()))

# ── 4. Timing field check — at least one numeric timing value must be positive ─
# Walk top-level keys and each run dict (if a 'runs' list is present).
candidates = list(d.items())
for run in d.get("runs", []):
    if isinstance(run, dict):
        candidates.extend(run.items())

timing_pairs = [
    (k, v) for k, v in candidates
    if any(t in k.lower() for t in ("time", "fps", "latency", "throughput"))
]

if not timing_pairs:
    print("ERROR: no timing fields found in JSON", file=sys.stderr)
    sys.exit(1)

# Keep only scalar (int/float) values; lists/dicts/etc. are skipped — the
# requirement is that at least one timing field holds a real positive number.
scalar_timing = [(k, v) for k, v in timing_pairs if isinstance(v, (int, float))]

if not scalar_timing:
    print("ERROR: no scalar timing fields found — all timing values are non-numeric", file=sys.stderr)
    sys.exit(1)

invalid = [(k, v) for k, v in scalar_timing if v <= 0]
if invalid:
    for k, v in invalid:
        print(f"ERROR: timing field '{k}' has invalid value: {v!r}", file=sys.stderr)
    sys.exit(1)

print(f"Timing check passed: validated {len(scalar_timing)} scalar timing field(s)")
PYEOF
)
PYTHON_EXIT=$?

# ── 5. Report python3 outcome ──────────────────────────────────────────────────
if [ $PYTHON_EXIT -ne 0 ]; then
    echo "JSON VALIDATION FAILED: file is not valid JSON"
    exit 1
fi

echo "$PYTHON_OUTPUT"

# ── 6. Check all expected output files exist and are non-zero size ─────────────
echo ""
echo "=== Checking companion output files ==="

check_glob() {
    local label="$1"
    local pattern="$2"
    local found=0

    for f in $pattern; do
        if [ -f "$f" ] && [ -s "$f" ]; then
            echo "  [OK]   $f"
            found=1
        elif [ -f "$f" ]; then
            echo "  [FAIL] $f — exists but is zero size"
            OVERALL_FAILED=1
        fi
    done

    if [ "$found" -eq 0 ]; then
        echo "  [FAIL] no non-empty $label file found (pattern: $pattern)"
        OVERALL_FAILED=1
    fi
}

check_glob ".md report"    "*.md"
check_glob ".mp4 video"    "*.mp4"
check_glob ".png frame"    "*.png"

echo ""

# ── 7. Final result ────────────────────────────────────────────────────────────
if [ "$OVERALL_FAILED" -ne 0 ]; then
    echo "JSON VALIDATION FAILED: one or more companion output files missing or empty"
    exit 1
fi

echo "JSON VALIDATION PASSED"
exit 0
