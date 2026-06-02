#!/usr/bin/env bash
set -euo pipefail

# Step 1: Generate synthetic input image
echo "Generating input image..."
python generate_input_image.py

# Step 2: Build Docker image
echo "Building Docker image..."
docker build -f Dockerfile.cosmos -t cosmos-rocm .

# Step 3: Run benchmark inside container
echo "Running Cosmos 2.5 benchmark..."
docker run --rm \
  --device=/dev/kfd \
  --device=/dev/dri \
  --group-add video \
  --group-add render \
  --security-opt seccomp=unconfined \
  --ipc=host \
  --shm-size 16G \
  -e HIP_VISIBLE_DEVICES=0 \
  -v ~/.cache/huggingface:/root/.cache/huggingface \
  -v $(pwd):/workspace \
  -w /workspace \
  cosmos-rocm python benchmark_cosmos.py

echo "Benchmark complete!"

# Step 4: Validate all expected artifacts exist and are non-zero size
echo "Validating benchmark artifacts..."
FAILED=0
for f in cosmos_benchmark_results.md cosmos_benchmark_results.json \
         cosmos_output_bf16_5fps.mp4 cosmos_output_bf16_16fps.mp4 \
         cosmos_output_fp16_5fps.mp4 cosmos_output_fp16_16fps.mp4 \
         cosmos_frame_bf16_first.png cosmos_frame_bf16_last.png \
         cosmos_frame_fp16_first.png cosmos_frame_fp16_last.png \
         input_frame.png; do
  if [ ! -s "$f" ]; then
    echo "FATAL: Expected artifact '$f' is missing or empty!" >&2
    FAILED=1
  fi
done
if [ "$FAILED" -ne 0 ]; then
  echo "Artifact validation failed — aborting." >&2
  exit 1
fi
echo "All artifacts validated (non-zero size)."

# Step 5: Commit all benchmark artifacts
echo "Committing benchmark artifacts..."
git add \
  cosmos_benchmark_results.md cosmos_benchmark_results.json \
  cosmos_output_bf16_5fps.mp4 cosmos_output_bf16_16fps.mp4 \
  cosmos_output_fp16_5fps.mp4 cosmos_output_fp16_16fps.mp4 \
  cosmos_frame_bf16_first.png cosmos_frame_bf16_last.png \
  cosmos_frame_fp16_first.png cosmos_frame_fp16_last.png \
  input_frame.png
git commit -m "Add Cosmos 2.5 benchmark artifacts"

# Step 6: Final summary (informational — all artifacts already validated above)
echo '=== Git Commit ==='
git log --oneline -1

echo ''
echo '=== Artifact Listing ==='
ls -lh cosmos_benchmark_results.md cosmos_benchmark_results.json \
      cosmos_output_bf16_5fps.mp4 cosmos_output_bf16_16fps.mp4 \
      cosmos_output_fp16_5fps.mp4 cosmos_output_fp16_16fps.mp4 \
      cosmos_frame_bf16_first.png cosmos_frame_bf16_last.png \
      cosmos_frame_fp16_first.png cosmos_frame_fp16_last.png \
      input_frame.png

echo ''
echo '=== Report Preview (first 50 lines) ==='
head -50 cosmos_benchmark_results.md
