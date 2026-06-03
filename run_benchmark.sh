#!/usr/bin/env bash
set -euo pipefail

# ---------------------------------------------------------------------------
# Section 2 — Script directory constant
# ---------------------------------------------------------------------------
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# ---------------------------------------------------------------------------
# Section 3 — Default variables
# ---------------------------------------------------------------------------
MODEL_DIR=""
OUTPUT_DIR="$(pwd)/output"
PRECISION="both"
BUILD_ONLY=false
SKIP_BUILD=false

# ---------------------------------------------------------------------------
# Section 4 — usage() function
# ---------------------------------------------------------------------------
usage() {
  cat <<EOF
Usage: $(basename "$0") [OPTIONS]

Run the Cosmos MI300x inference benchmark inside a Docker container.

Options:
  --model-dir PATH      Path to downloaded model weights directory
  --output-dir PATH     Output directory (default: ./output)
  --precision MODE      fp16, bf16, or both (default: both)
  --build-only          Build the Docker image and exit
  --skip-build          Skip Docker image build, use existing image
  -h, --help            Show help and exit
EOF
  exit 0
}

# ---------------------------------------------------------------------------
# Section 5 — Argument parsing loop
# ---------------------------------------------------------------------------
while [[ $# -gt 0 ]]; do
  case "$1" in
    --model-dir)   MODEL_DIR="$2"; shift 2 ;;
    --output-dir)  OUTPUT_DIR="$2"; shift 2 ;;
    --precision)   PRECISION="$2"; shift 2 ;;
    --build-only)  BUILD_ONLY=true; shift 1 ;;
    --skip-build)  SKIP_BUILD=true; shift 1 ;;
    -h|--help)     usage ;;
    *)             echo "❌ Unknown option: $1"; usage ;;
  esac
done

# ---------------------------------------------------------------------------
# Section 6 — Validation block
# ---------------------------------------------------------------------------
if [[ "$BUILD_ONLY" == false && -z "$MODEL_DIR" ]]; then
  echo "❌ --model-dir is required when not using --build-only."
  echo "   Download the model weights first, e.g.:"
  echo "     huggingface-cli download nvidia/Cosmos-1.0-Diffusion-7B-Text2World --local-dir ./models"
  echo "   Then pass the path:  --model-dir ./models"
  exit 1
fi

if [[ -n "$MODEL_DIR" && ! -d "$MODEL_DIR" ]]; then
  echo "❌ Model directory does not exist: $MODEL_DIR"
  exit 1
fi

# ---------------------------------------------------------------------------
# Section 7 — Prerequisites checks (🔍 prefix)
# ---------------------------------------------------------------------------
echo "🔍 Checking prerequisites..."

if ! command -v docker &>/dev/null; then
  echo "❌ Docker is not installed. Please install Docker first."
  exit 1
fi

if ! docker info &>/dev/null; then
  echo "❌ Docker daemon is not running. Please start Docker first."
  exit 1
fi

if ! command -v rocm-smi &>/dev/null && [[ ! -e /dev/kfd ]]; then
  echo "⚠️  ROCm not detected (no rocm-smi command and /dev/kfd not found). GPU passthrough may fail."
fi

# ---------------------------------------------------------------------------
# Section 8 — Create output directory
# ---------------------------------------------------------------------------
mkdir -p "$OUTPUT_DIR"

# ---------------------------------------------------------------------------
# Section 9 — Build step (🔨 prefix)
# ---------------------------------------------------------------------------
if [[ "$SKIP_BUILD" == true ]]; then
  echo "🔨 Skipping Docker image build (--skip-build specified)."
else
  echo "🔨 Building Docker image cosmos-mi300x:latest ..."
  docker build \
    --progress=plain \
    --tag cosmos-mi300x:latest \
    --file Dockerfile \
    .
fi

if [[ "$BUILD_ONLY" == true ]]; then
  echo "✅ Docker image built successfully. Exiting (--build-only)."
  exit 0
fi

# ---------------------------------------------------------------------------
# Section 10 — Run step (🚀 prefix)
# ---------------------------------------------------------------------------
echo "🚀 Launching benchmark container (precision=${PRECISION}) ..."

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

# ---------------------------------------------------------------------------
# Section 11 — Post-run section (✅ prefix)
# ---------------------------------------------------------------------------
cp "${OUTPUT_DIR}/benchmark_report.md" "${SCRIPT_DIR}/" 2>/dev/null || true

echo ""
echo "✅ Benchmark complete!"
echo "   📄 Report:    ${SCRIPT_DIR}/benchmark_report.md"
echo "   📂 Output:    ${OUTPUT_DIR}"
echo "   Generated video files and timing logs are in the output directory."
