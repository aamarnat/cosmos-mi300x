#!/usr/bin/env bash
set -euo pipefail

NUM_RUNS=3
ARGS=()
while [[ $# -gt 0 ]]; do
  case "$1" in
    --num_runs) NUM_RUNS="$2"; shift 2 ;;
    *) ARGS+=("$1"); shift ;;
  esac
done

echo "===== Running BF16 inference ====="
python /workspace/scripts/run_inference.py --precision bf16 --num_runs "$NUM_RUNS" "${ARGS[@]+"${ARGS[@]}"}"

echo ""
echo "===== Running FP16 inference ====="
python /workspace/scripts/run_inference.py --precision fp16 --num_runs "$NUM_RUNS" "${ARGS[@]+"${ARGS[@]}"}"

echo ""
echo "===== All runs complete ====="
