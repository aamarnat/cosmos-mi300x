#!/usr/bin/env bash
# validate_json.sh — validates cosmos_benchmark_results.json

set -euo pipefail

JSON_FILE="cosmos_benchmark_results.json"

# ── 1. Existence and non-zero size ────────────────────────────────────────────
if [ ! -f "$JSON_FILE" ]; then
    echo "JSON VALIDATION FAILED: $JSON_FILE does not exist"
    exit 1
fi

if [ ! -s "$JSON_FILE" ]; then
    echo "JSON VALIDATION FAILED: $JSON_FILE is empty (zero size)"
    exit 1
fi

echo "File check passed: $JSON_FILE exists and is non-zero size"

# ── 2. Parse with python3 json.load() ────────────────────────────────────────
PYTHON_OUTPUT=$(python3 - <<'PYEOF' 2>&1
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

# ── 4. Meaningful data check ──────────────────────────────────────────────────
if not d:
    print("ERROR: loaded dict is empty — no keys found", file=sys.stderr)
    sys.exit(1)

print("JSON valid, keys:", list(d.keys()))
PYEOF
)
PYTHON_EXIT=$?

# ── 3. Report python3 outcome ─────────────────────────────────────────────────
if [ $PYTHON_EXIT -ne 0 ]; then
    echo "JSON VALIDATION FAILED: file is not valid JSON"
    echo "  Detail: $PYTHON_OUTPUT"
    exit 1
fi

echo "$PYTHON_OUTPUT"

# ── 5. Success ────────────────────────────────────────────────────────────────
echo "JSON VALIDATION PASSED"
exit 0
