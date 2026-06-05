#!/bin/bash
set -euo pipefail

echo '=== Generating input image ==='
python generate_input_image.py

echo '=== Applying Cosmos patches ==='
python patch_cosmos.py

echo '=== Running FP16 inference ==='
python run_cosmos_inference.py --precision fp16 --output-video cosmos_output_fp16.mp4 --num-frames 24 --dt 0.2 --steps 50 2>&1 | tee run_fp16.log

echo '=== Running BF16 inference ==='
python run_cosmos_inference.py --precision bf16 --output-video cosmos_output_bf16.mp4 --num-frames 24 --dt 0.2 --steps 50 2>&1 | tee run_bf16.log

echo '=== Generating benchmark report ==='
python generate_report.py --fp16-log run_fp16.log --bf16-log run_bf16.log

echo 'Benchmark complete. Report: cosmos_benchmark_results.md'
