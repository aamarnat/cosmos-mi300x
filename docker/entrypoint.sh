#!/bin/bash
set -e

echo "=== Cosmos 2.5 ROCm Container ==="
echo "ROCm: $(cat /opt/rocm/.info/version 2>/dev/null || echo unknown)"
echo "PyTorch: $(python -c 'import torch; print(torch.__version__)' 2>/dev/null || echo unknown)"
echo "GPU: $(python -c 'import torch; print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else "NOT FOUND")' 2>/dev/null || echo unknown)"

# Install cosmos_rocm shim if not already installed
if ! python -c "import cosmos_rocm" 2>/dev/null; then
    echo "Installing cosmos_rocm shim..."
    pip install -e /workspace/cosmos_rocm --quiet 2>/dev/null || \
        export PYTHONPATH="/workspace:${PYTHONPATH}"
fi

# Install Cosmos in editable mode if present and not installed
if [ -d "/workspace/Cosmos" ] && ! python -c "import cosmos" 2>/dev/null; then
    echo "Installing Cosmos from /workspace/Cosmos..."
    cd /workspace/Cosmos && pip install -e . --no-deps --quiet 2>/dev/null || true
    cd /workspace
fi

exec "$@"
