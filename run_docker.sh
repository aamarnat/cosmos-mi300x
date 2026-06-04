#!/usr/bin/env bash
set -euo pipefail

###############################################################################
# run_docker.sh – Launch the cosmos-mi300x container with full ROCm/MI300X
#                 device passthrough and sensible defaults.
###############################################################################

# ── Defaults ────────────────────────────────────────────────────────────────
MODEL_DIR="/models"
GPU_ID="0"
CMD="bash"

# ── Usage / help ────────────────────────────────────────────────────────────
usage() {
    cat <<EOF
Usage: $(basename "$0") [OPTIONS]

Launch the cosmos-mi300x Docker container with AMD MI300X GPU passthrough.

Options:
  --model-dir PATH   Host path to model weights          (default: /models)
  --gpu-id    INT    HIP device index to expose           (default: 0)
  --cmd       "CMD"  Command to run inside the container  (default: bash)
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

  # Quick test — verify PyTorch can see the GPU
  $(basename "$0") --cmd "python -c 'import torch; print(torch.cuda.is_available())'"
EOF
    exit 0
}

# ── Argument parsing (while + case, shift consumed args) ────────────────────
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

# ── Auto-build: build the image if cosmos-mi300x:latest doesn't exist ──────
if ! docker image inspect cosmos-mi300x:latest >/dev/null 2>&1; then
    echo "Image cosmos-mi300x:latest not found — building from Dockerfile …"
    docker build -t cosmos-mi300x:latest .
fi

# ── Launch container ────────────────────────────────────────────────────────
#
# Environment variable notes for the MI300X flags set below:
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
  --health-cmd "python -c 'import torch; assert torch.cuda.is_available()'" \
  --health-interval 30s \
  --health-timeout 30s \
  --health-start-period 10s \
  --health-retries 3 \
  -v "${MODEL_DIR}:/models" \
  -v "$(pwd)/outputs:/workspace/outputs" \
  -e HSA_OVERRIDE_GFX_VERSION=9.4.2 \
  -e PYTORCH_ROCM_ARCH=gfx942 \
  -e PYTORCH_HIP_ALLOC_CONF=expandable_segments:True \
  -e TORCH_BLAS_PREFER_HIPBLASLT=1 \
  -e HIP_VISIBLE_DEVICES="${GPU_ID}" \
  -e HF_HOME=/models/hf_cache \
  -e HUGGING_FACE_HUB_TOKEN="${HUGGING_FACE_HUB_TOKEN:-}" \
  cosmos-mi300x:latest \
  ${CMD}
