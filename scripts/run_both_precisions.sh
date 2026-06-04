#!/usr/bin/env bash
set -euo pipefail
echo "=== Running BF16 inference ==="
python /workspace/scripts/run_inference.py --precision bf16 "$@"
echo ""
echo "=== Running FP16 inference ==="
python /workspace/scripts/run_inference.py --precision fp16 "$@"
echo ""
echo "=== Both precisions complete. Run generate_report.py to produce cosmos_benchmark_results.md ==="
