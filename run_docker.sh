#!/usr/bin/env bash
set -euo pipefail

readonly IMAGE_NAME="cosmos-mi300x"
readonly IMAGE_TAG="1.0.0"
readonly IMAGE="${IMAGE_NAME}:${IMAGE_TAG}"

# ── Defaults ───────────────────────────────────────────────────────────
MODEL_DIR="/models"
GPU_ID="0"
CMD="bash"

# ── Usage ──────────────────────────────────────────────────────────────
usage() {
    cat <<EOF
Usage: $(basename "$0") [OPTIONS]

Launch an MI300X development container with ROCm GPU pass-through.

Options:
  --model-dir PATH   Host path mounted to /models inside the container
                     (default: /models)
  --gpu-id INT       Physical GPU device index to expose via HIP_VISIBLE_DEVICES
                     (default: 0)
  --cmd "CMD"        Command to run inside the container
                     (default: bash)
  --help, -h         Show this help message and exit

Examples:
  # Launch with defaults (GPU 0, interactive bash shell)
  $(basename "$0")

  # Launch with all flags specified
  $(basename "$0") --model-dir /data/my-models --gpu-id 2 --cmd "python3 train.py --epochs 10"
EOF
}

# ── Argument parsing ───────────────────────────────────────────────────
while [[ $# -gt 0 ]]; do
    case "$1" in
        --model-dir)
            MODEL_DIR="$2"
            shift 2
            ;;
        --gpu-id)
            GPU_ID="$2"
            shift 2
            ;;
        --cmd)
            CMD="$2"
            shift 2
            ;;
        --help|-h)
            usage
            exit 0
            ;;
        *)
            echo "Unknown option: $1" >&2
            usage >&2
            exit 1
            ;;
    esac
done

# ── Validate GPU_ID ───────────────────────────────────────────────────
if [[ ! "${GPU_ID}" =~ ^[0-9]+$ ]]; then
    echo "ERROR: --gpu-id must be a non-negative integer, got '${GPU_ID}'" >&2
    exit 1
fi

# ── Pre-flight validation — device nodes ──────────────────────────────
if [[ ! -e /dev/kfd ]]; then
    echo "ERROR: /dev/kfd not found. Is this an AMD GPU host with ROCm kernel driver loaded?" >&2
    exit 1
fi

if [[ ! -d /dev/dri ]]; then
    echo "ERROR: /dev/dri not found. DRI render nodes are required for GPU access." >&2
    exit 1
fi

# ── Pre-flight validation — GPU visibility check ─────────────────────
if command -v rocm-smi &>/dev/null; then
    if ! rocm-smi --showid --device "${GPU_ID}" &>/dev/null; then
        echo "WARNING: rocm-smi cannot find GPU device ${GPU_ID}. Proceeding anyway, but the container may fail." >&2
    fi
fi

# ── Auto-build ────────────────────────────────────────────────────────
if ! docker image inspect "${IMAGE}" &>/dev/null; then
    echo "Image ${IMAGE} not found locally. Building..."
    docker build -t "${IMAGE}" .
fi

# ── Non-obvious environment variables ──────────────────────────────────
# HSA_OVERRIDE_GFX_VERSION=9.4.2
#   Forces the HSA runtime to report gfx942 ISA. Required because some
#   ROCm user-space components do not yet enumerate MI300X natively.
#
# PYTORCH_ROCM_ARCH=gfx942
#   Tells PyTorch which GPU architecture to target for JIT kernel compilation.
#
# PYTORCH_HIP_ALLOC_CONF=expandable_segments:True
#   Enables expandable memory segments in the HIP caching allocator,
#   reducing OOM errors from memory fragmentation on large-VRAM GPUs.
#
# TORCH_BLAS_PREFER_HIPBLASLT=1
#   Prefers hipBLASLt over rocBLAS for GEMM operations, yielding better
#   performance on MI300X for transformer workloads.
#
# HIP_VISIBLE_DEVICES
#   Restricts which physical GPU(s) are visible inside the container.
#
# HF_HOME
#   Redirects Hugging Face cache into the mounted model volume so
#   downloads persist across container restarts.
#
# HUGGING_FACE_HUB_TOKEN
#   Optional. Passed through from the host for gated-model downloads.
# ───────────────────────────────────────────────────────────────────────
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
  --health-cmd="python3 -c \"import torch; assert torch.cuda.is_available(), 'No GPU'; print('GPU OK:', torch.cuda.get_device_name(0))\"" \
  --health-interval=30s \
  --health-timeout=10s \
  --health-retries=3 \
  "${IMAGE}" \
  ${CMD}
