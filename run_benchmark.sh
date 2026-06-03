#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

mkdir -p outputs

echo '=== Generating input image ==='
python assets/generate_image.py

echo ''
echo '=== Collecting system info ==='
python sysinfo.py | tee outputs/sysinfo.json

echo ''
echo '=== Running BF16 inference ==='
python inference.py --precision bf16 2>&1 | tee outputs/bf16_run.log

echo ''
echo '=== Running FP16 inference ==='
python inference.py --precision fp16 2>&1 | tee outputs/fp16_run.log

echo ''
echo '=== Generating report ==='
if [ -f generate_report.py ]; then
    python generate_report.py \
        --bf16-timing outputs/timing_bf16.json \
        --fp16-timing outputs/timing_fp16.json
else
    echo 'generate_report.py not found, skipping report generation'
fi

echo ''
echo '=== Done. Results in outputs/ ==='
ls -la outputs/
