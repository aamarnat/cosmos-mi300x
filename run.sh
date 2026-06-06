#!/usr/bin/env bash
set -euo pipefail

# --- HF_TOKEN validation ---
if [ -z "${HF_TOKEN:-}" ]; then
    echo "ERROR: HF_TOKEN environment variable is not set." >&2
    echo "Please export HF_TOKEN=<your_huggingface_token> before running." >&2
    exit 1
fi

# --- Create host directories for volume mounts ---
mkdir -p ./output ./hf_cache

# --- Build Docker image ---
echo "Building Docker image cosmos-rocm..."
docker build -f Dockerfile.cosmos -t cosmos-rocm .

# WARNING: The first run triggers MIOpen kernel auto-tuning which can take
# 10-30 minutes. Do NOT kill the container early — the tuning results are
# cached for subsequent runs.

# --- Run inference container ---
echo "Running cosmos-rocm container..."
docker run \
    --rm \
    --device /dev/kfd --device /dev/dri --group-add video \
    --shm-size 16g \
    -e ROCR_VISIBLE_DEVICES=0 \
    -e HSA_FORCE_FINE_GRAIN_PCIE=1 \
    -e HF_TOKEN=$HF_TOKEN \
    -e HF_HOME=/workspace/hf_cache \
    -v $(pwd)/output:/workspace/output \
    -v $(pwd)/hf_cache:/workspace/hf_cache \
    cosmos-rocm \
    bash -c "python generate_input.py && python inference.py"

echo "Done. Results in ./output/cosmos_benchmark_results.md"
