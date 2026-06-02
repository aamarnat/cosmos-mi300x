#!/usr/bin/env bash
# chmod +x run_cosmos.sh
#
# run_cosmos.sh — Orchestrates the full Cosmos benchmark workflow:
#   1. Generate input image (runs locally, before Docker)
#   2. Build the ROCm-based Docker image
#   3. Run the benchmark inside the container
#   4. Print a summary of all expected output files
#
# Usage:
#   chmod +x run_cosmos.sh
#   ./run_cosmos.sh

set -euo pipefail

# ---------------------------------------------------------------------------
# Banner
# ---------------------------------------------------------------------------
SCRIPT_NAME="$(basename "${BASH_SOURCE[0]}")"
TIMESTAMP="$(date '+%Y-%m-%d %H:%M:%S')"

echo "============================================================"
echo "  ${SCRIPT_NAME}"
echo "  Started at: ${TIMESTAMP}"
echo "============================================================"
echo ""

# ---------------------------------------------------------------------------
# Step 1 — Generate input image (runs locally, before Docker)
# ---------------------------------------------------------------------------
echo '==> Step 1: Generating input image...'

# Run the local Python helper that produces input_frame.png.
# This must succeed before we attempt anything inside Docker.
python3 generate_input_image.py

# Verify the expected output file was actually created.
if [[ ! -f "input_frame.png" ]]; then
    echo "ERROR: input_frame.png was not created by generate_input_image.py" >&2
    exit 1
fi

echo "    input_frame.png verified."
echo ""

# ---------------------------------------------------------------------------
# Step 2 — Build Docker image
# ---------------------------------------------------------------------------
echo '==> Step 2: Building Docker image...'

# Build the ROCm-compatible image using the project-specific Dockerfile.
# The resulting image is tagged 'cosmos-rocm' for use in Step 3.
docker build -f Dockerfile.cosmos -t cosmos-rocm .

echo "    Docker image 'cosmos-rocm' built successfully."
echo ""

# ---------------------------------------------------------------------------
# Step 3 — Run benchmark in container
# ---------------------------------------------------------------------------
echo '==> Step 3: Running Cosmos benchmark...'

# Run benchmark_cosmos.py inside the cosmos-rocm container.
#
# Flag notes:
#   --device=/dev/kfd          : exposes the KFD (kernel fusion driver) for ROCm
#   --device=/dev/dri          : exposes DRM render nodes for GPU access
#   --group-add video          : adds the container user to the 'video' group (required
#                                by ROCm to access /dev/dri render nodes)
#   --security-opt seccomp=unconfined : required for ROCm HSA runtime syscalls
#   --ipc=host                 : shares the host IPC namespace (needed by ROCm)
#   --shm-size 16G             : enlarges /dev/shm for large model tensors
#   -e HIP_VISIBLE_DEVICES=0   : restricts ROCm to GPU 0
#   -v ...huggingface          : mounts the HF model cache so weights are reused
#                                across runs without re-downloading
#   -v $(pwd):/workspace       : mounts the current directory as /workspace so
#                                all output files (JSON, Markdown, MP4, PNG) are
#                                written back to the host filesystem
#   -w /workspace              : sets the working directory inside the container
docker run --rm \
    --device=/dev/kfd \
    --device=/dev/dri \
    --group-add video \
    --security-opt seccomp=unconfined \
    --ipc=host \
    --shm-size 16G \
    -e HIP_VISIBLE_DEVICES=0 \
    -v "$HOME/.cache/huggingface:/root/.cache/huggingface" \
    -v "$(pwd):/workspace" \
    -w /workspace \
    cosmos-rocm \
    python benchmark_cosmos.py

echo "    Benchmark container exited successfully."
echo ""

# ---------------------------------------------------------------------------
# Step 4 — Print success message and file summary
# ---------------------------------------------------------------------------
echo '==> Step 4: Benchmark complete — output file summary'
echo ""

# Full list of files expected to be produced by the benchmark run.
# Video outputs: four combinations of dtype (bf16/fp16) x fps (5/16).
# Frame images: first and last frame extracted for each dtype.
# Reports: Markdown human-readable report and JSON machine-readable results.
# Input:   the generated input frame used as conditioning image.
EXPECTED_FILES=(
    "cosmos_output_bf16_5fps.mp4"
    "cosmos_output_bf16_16fps.mp4"
    "cosmos_output_fp16_5fps.mp4"
    "cosmos_output_fp16_16fps.mp4"
    "cosmos_bf16_frame_first.png"
    "cosmos_bf16_frame_last.png"
    "cosmos_fp16_frame_first.png"
    "cosmos_fp16_frame_last.png"
    "cosmos_benchmark_results.md"
    "cosmos_benchmark_results.json"
    "input_frame.png"
)

FOUND=0
MISSING=0

echo "    File                              Status"
echo "    --------------------------------- -------"

for FILE in "${EXPECTED_FILES[@]}"; do
    if [[ -f "${FILE}" ]]; then
        printf "    %-33s %s\n" "${FILE}" "FOUND"
        FOUND=$(( FOUND + 1 ))
    else
        printf "    %-33s %s\n" "${FILE}" "MISSING"
        MISSING=$(( MISSING + 1 ))
    fi
done

echo ""
echo "    Summary: ${FOUND} found, ${MISSING} missing (of ${#EXPECTED_FILES[@]} expected)"
echo ""

# Warn if any outputs are absent — the benchmark may have failed silently.
if [[ "${MISSING}" -gt 0 ]]; then
    echo "WARNING: ${MISSING} expected output file(s) were not found." >&2
    echo "         Check the benchmark log above for errors." >&2
fi

echo "============================================================"
echo "  ${SCRIPT_NAME} finished at: $(date '+%Y-%m-%d %H:%M:%S')"
echo "============================================================"
