#!/bin/bash
# entrypoint.sh — Docker container entrypoint for ROCm/GPU workloads.
# Note: Dockerfile will `chmod +x` this script during the image build.

set -e

# ─────────────────────────────────────────────
# Banner
# ─────────────────────────────────────────────
echo "=============================================="
echo "  ROCm / GPU Environment"
echo "  ROCm version : ${ROCM_VERSION:-<not set>}"
echo "  GPU arch target: ${GPU_ARCH_TARGET:-<not set>}"
echo "=============================================="

# ─────────────────────────────────────────────
# GPU validation
# ─────────────────────────────────────────────
echo "[entrypoint] Running GPU validation..."

if ! python3 - <<'PYEOF'
import torch
assert torch.cuda.is_available(), 'ROCm/CUDA device not available'
print(f'GPU validated: {torch.cuda.get_device_name(0)}')
print(f'Number of GPUs: {torch.cuda.device_count()}')
print(f'PyTorch version: {torch.__version__}')
PYEOF
then
    echo ""
    echo "ERROR: GPU validation failed." >&2
    echo "       Ensure a ROCm/CUDA-capable device is visible to the container" >&2
    echo "       and that PyTorch was built with the correct GPU backend." >&2
    exit 1
fi

echo "[entrypoint] GPU validation passed."
echo ""

# ─────────────────────────────────────────────
# Hand off to the command supplied by the caller
# ─────────────────────────────────────────────
exec "$@"
