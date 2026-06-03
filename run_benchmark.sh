#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

MODEL_DIR=""
OUTPUT_DIR="$(pwd)/output"
PRECISION="both"
BUILD_ONLY=false
SKIP_BUILD=false

usage() {
    cat <<EOF
Usage: $(basename "$0") [OPTIONS]

Options:
  --model-dir PATH       Path to the model weights directory (required unless --build-only)
  --output-dir PATH      Path to the output directory (default: \$(pwd)/output)
  --precision MODE       Inference precision: fp16, bf16, or both (default: both)
  --build-only           Only build the Docker image, then exit
  --skip-build           Skip the Docker image build step
  -h, --help             Show this help message and exit
EOF
    exit 0
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --model-dir)
            MODEL_DIR="$2"
            shift 2
            ;;
        --output-dir)
            OUTPUT_DIR="$2"
            shift 2
            ;;
        --precision)
            PRECISION="$2"
            shift 2
            ;;
        --build-only)
            BUILD_ONLY=true
            shift 1
            ;;
        --skip-build)
            SKIP_BUILD=true
            shift 1
            ;;
        -h|--help)
            usage
            ;;
        *)
            echo "❌ Unknown flag: $1"
            usage
            ;;
    esac
done

if [[ "$BUILD_ONLY" == false && -z "$MODEL_DIR" ]]; then
    echo "❌ --model-dir is required when not using --build-only."
    echo "   Download the model weights first, e.g.:"
    echo "     huggingface-cli download nvidia/Cosmos-1.0-Diffusion-7B-Text2World --local-dir /path/to/models"
    exit 1
fi

if [[ -n "$MODEL_DIR" && ! -d "$MODEL_DIR" ]]; then
    echo "❌ Model directory does not exist: $MODEL_DIR"
    exit 1
fi

echo "🔍 Checking prerequisites..."

command -v docker &>/dev/null || { echo "❌ docker not found"; exit 1; }
docker info &>/dev/null || { echo "❌ Docker daemon not running"; exit 1; }

if ! command -v rocm-smi &>/dev/null && [[ ! -e /dev/kfd ]]; then
    echo "⚠️  ROCm not detected (no rocm-smi command and /dev/kfd not found). AMD GPU support may be unavailable."
fi

mkdir -p "$OUTPUT_DIR"

if [[ "$SKIP_BUILD" == false ]]; then
    echo "🔨 Building Docker image cosmos-mi300x:latest..."
    docker build --progress=plain --tag cosmos-mi300x:latest --file Dockerfile .
fi

if [[ "$BUILD_ONLY" == true ]]; then
    echo "✅ Docker image built successfully. Exiting (--build-only)."
    exit 0
fi

echo "🚀 Running inference container..."
docker run --rm \
    --device=/dev/kfd \
    --device=/dev/dri \
    --group-add video \
    --group-add render \
    --shm-size=16g \
    --ipc=host \
    --security-opt seccomp=unconfined \
    --ulimit memlock=-1:-1 \
    -e HIP_VISIBLE_DEVICES=0 \
    -e HSA_OVERRIDE_GFX_VERSION=9.4.2 \
    -e PYTORCH_HIP_ALLOC_CONF=expandable_segments:True \
    -e TOKENIZERS_PARALLELISM=false \
    -e TRANSFORMERS_VERBOSITY=warning \
    -e DIFFUSERS_VERBOSITY=warning \
    -e HF_HOME=/models/hf_cache \
    -v "${MODEL_DIR}:/models:ro" \
    -v "${OUTPUT_DIR}:/output" \
    -v "${SCRIPT_DIR}/scripts:/workspace/scripts:ro" \
    -v "${SCRIPT_DIR}/input:/workspace/input" \
    cosmos-mi300x:latest \
    bash -c "python /workspace/scripts/generate_input_image.py && python /workspace/scripts/run_inference.py --precision ${PRECISION} && python /workspace/scripts/generate_report.py"

echo "✅ Benchmark run complete!"
cp "${OUTPUT_DIR}/benchmark_report.md" "${SCRIPT_DIR}/" 2>/dev/null || true
echo ""
echo "===== Summary ====="
echo "  Benchmark report : ${SCRIPT_DIR}/benchmark_report.md"
echo "  Output directory : ${OUTPUT_DIR}"
echo "  Video files and timing logs are available in the output directory."
echo "==================="
