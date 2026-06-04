#!/usr/bin/env bash
set -euo pipefail

###############################################################################
# run_docker.sh – Launch the cosmos-mi300x container with full ROCm/MI300X
#                 device passthrough and sensible defaults.
#
# Image tagging strategy:
#   The image is tagged with a SHA-256 digest of the Dockerfile so that every
#   change to the build definition produces a new, unique, reproducible tag.
#   A human-readable "cosmos-mi300x:latest" alias is also applied for
#   convenience, but all internal references use the content-hash tag.
###############################################################################

# ── Defaults ────────────────────────────────────────────────────────────────
MODEL_DIR="/models"
GPU_ID="0"
CMD="bash"
IMAGE_REPO="cosmos-mi300x"

# ── Usage / help ────────────────────────────────────────────────────────────
usage() {
    cat <<EOF
Usage: $(basename "$0") [OPTIONS]

Launch the cosmos-mi300x Docker container with AMD MI300X GPU passthrough.

Options:
  --model-dir PATH   Host path to model weights (default: /models)
  --gpu-id    INT    HIP device index to expose   (default: 0)
  --cmd       "CMD"  Command to run in container   (default: bash)
  -h, --help         Show this help message and exit

Defaults:
  MODEL_DIR = /models
  GPU_ID    = 0
  CMD       = bash

Examples:
  # Interactive shell with defaults
  $(basename "$0")

  # Run inference on GPU 2, models stored in /data/weights
  $(basename "$0") --model-dir /data/weights --gpu-id 2 --cmd "python inference.py"

  # Quick test
  $(basename "$0") --cmd "python -c 'import torch; print(torch.cuda.is_available())'"
EOF
    exit 0
}

# ── Argument parsing ────────────────────────────────────────────────────────
while [[ $# -gt 0 ]]; do
    case "$1" in
        --model-dir)
            if [[ $# -lt 2 ]]; then
                echo "ERROR: --model-dir requires a PATH argument." >&2
                exit 1
            fi
            MODEL_DIR="$2"
            shift 2
            ;;
        --gpu-id)
            if [[ $# -lt 2 ]]; then
                echo "ERROR: --gpu-id requires an INT argument." >&2
                exit 1
            fi
            GPU_ID="$2"
            shift 2
            ;;
        --cmd)
            if [[ $# -lt 2 ]]; then
                echo "ERROR: --cmd requires a CMD argument." >&2
                exit 1
            fi
            CMD="$2"
            shift 2
            ;;
        -h|--help)
            usage
            ;;
        *)
            echo "Unknown option: $1" >&2
            echo "Run '$(basename "$0") --help' for usage information." >&2
            exit 1
            ;;
    esac
done

# ── Pre-flight validation ──────────────────────────────────────────────────
if [[ ! -e /dev/kfd ]]; then
    echo "ERROR: /dev/kfd not found. Is this an AMD GPU host with ROCm kernel driver loaded?" >&2
    exit 1
fi

# ── Compute content-hash image tag from Dockerfile ─────────────────────────
# Produces a reproducible, pinned tag (e.g. cosmos-mi300x:sha-ab3f17c8) that
# changes only when the Dockerfile itself changes.
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
DOCKERFILE_PATH="${SCRIPT_DIR}/Dockerfile"

if [[ ! -f "${DOCKERFILE_PATH}" ]]; then
    echo "ERROR: Dockerfile not found at ${DOCKERFILE_PATH}" >&2
    exit 1
fi

DOCKERFILE_HASH="$(sha256sum "${DOCKERFILE_PATH}" | cut -c1-12)"
IMAGE_TAG="sha-${DOCKERFILE_HASH}"
IMAGE_REF="${IMAGE_REPO}:${IMAGE_TAG}"

# ── Auto-build image if the pinned tag doesn't exist ───────────────────────
if ! docker image inspect "${IMAGE_REF}" >/dev/null 2>&1; then
    echo "Image ${IMAGE_REF} not found – building from Dockerfile …"
    docker build -t "${IMAGE_REF}" -t "${IMAGE_REPO}:latest" "${SCRIPT_DIR}"
else
    echo "Using existing image ${IMAGE_REF}"
fi

# ── GPU visibility validation ──────────────────────────────────────────────
# Run a lightweight throwaway container to confirm the GPU is actually
# accessible inside the container runtime, not just that /dev/kfd exists
# on the host.
echo "Validating GPU visibility inside container (GPU ${GPU_ID}) …"
if ! docker run --rm \
    --device=/dev/kfd \
    --device=/dev/dri \
    --group-add video \
    --cap-add=SYS_PTRACE \
    --security-opt seccomp=unconfined \
    -e HIP_VISIBLE_DEVICES="${GPU_ID}" \
    -e HSA_OVERRIDE_GFX_VERSION=9.4.2 \
    "${IMAGE_REF}" \
    python -c "import torch; assert torch.cuda.is_available(), 'No GPU visible'; print('GPU OK:', torch.cuda.get_device_name(0))" \
    2>&1; then
    echo "ERROR: GPU visibility check failed. GPU ${GPU_ID} is not accessible inside the container." >&2
    exit 1
fi
echo "GPU validation passed."

# ── Launch container ────────────────────────────────────────────────────────
#
# Environment variable notes:
#
#   HSA_OVERRIDE_GFX_VERSION=9.4.2
#       Tell the ROCm HSA runtime to treat the GPU as gfx942 (MI300X).
#       Required when the installed ROCm build does not yet ship an exact
#       AMDGPU target ID for the hardware revision present on the host.
#
#   PYTORCH_HIP_ALLOC_CONF=expandable_segments:True
#       Enable the expandable-segments memory allocator in PyTorch's HIP
#       (ROCm) caching allocator.  This reduces fragmentation and avoids
#       premature OOM errors on large-memory GPUs like the MI300X (192 GB).
#
#   TORCH_BLAS_PREFER_HIPBLASLT=1
#       Prefer hipBLASLt (lightweight BLAS) over the legacy rocBLAS path
#       for GEMM operations, which can be significantly faster on MI300X.
#
exec docker run --rm -it \
  --device=/dev/kfd \
  --device=/dev/dri \
  --group-add video \
  --ipc=host \
  --cap-add=SYS_PTRACE \
  --security-opt seccomp=unconfined \
  --shm-size 16G \
  -v "${MODEL_DIR}:/models" \
  -v "$(pwd)/outputs:/workspace/outputs" \
  -e HSA_OVERRIDE_GFX_VERSION=9.4.2 \
  -e PYTORCH_ROCM_ARCH=gfx942 \
  -e PYTORCH_HIP_ALLOC_CONF=expandable_segments:True \
  -e TORCH_BLAS_PREFER_HIPBLASLT=1 \
  -e HIP_VISIBLE_DEVICES="${GPU_ID}" \
  -e HF_HOME=/models/hf_cache \
  -e HUGGING_FACE_HUB_TOKEN="${HUGGING_FACE_HUB_TOKEN:-}" \
  "${IMAGE_REF}" \
  ${CMD}
