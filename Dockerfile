FROM rocm/pytorch:rocm7.2.4_ubuntu24.04_py3.12_pytorch_release_2.10.0

# System packages for video encoding and image handling
RUN apt-get update && apt-get install -y --no-install-recommends \
    ffmpeg \
    libavcodec-dev \
    libavformat-dev \
    libswscale-dev \
    git \
    wget \
    curl \
    && rm -rf /var/lib/apt/lists/*

# Python dependencies — pinned for reproducibility
# NOTE: do NOT install flash_attn — diffusers path uses SDPA natively (T001 confirmed)
# NOTE: do NOT install bitsandbytes — not needed for fp16/bf16 inference
RUN pip install --no-cache-dir \
    "diffusers==0.31.0" \
    "transformers==4.45.0" \
    "accelerate==0.33.0" \
    "huggingface_hub[cli]==0.24.0" \
    "imageio[ffmpeg]==2.34.0" \
    "imageio-ffmpeg==0.5.1" \
    "Pillow==10.0.0" \
    "opencv-python-headless==4.9.0.80" \
    "numpy==1.26.0" \
    "scipy==1.13.0" \
    "einops==0.8.0" \
    "safetensors==0.4.3" \
    "sentencepiece==0.2.0" \
    "tokenizers==0.20.3" \
    "pytest==8.0.0" \
    "tqdm==4.66.0"

# GPU passthrough validation script (team rule: must validate ROCm/GPU inside container)
# This script is run at container startup when VALIDATE_GPU=1, or manually via ./validate_gpu.sh
RUN mkdir -p /workspace && printf '#!/bin/bash\n\
set -euo pipefail\n\
\n\
echo "=== GPU Passthrough Validation ==="\n\
echo ""\n\
\n\
# Step 1: Check rocm-smi is available and detects devices\n\
echo "[1/4] Checking rocm-smi..."\n\
if ! command -v rocm-smi &> /dev/null; then\n\
    echo "FAIL: rocm-smi not found in PATH"\n\
    exit 1\n\
fi\n\
rocm-smi --showid\n\
echo "PASS: rocm-smi detected GPU(s)"\n\
echo ""\n\
\n\
# Step 2: Check HIP runtime sees devices\n\
echo "[2/4] Checking HIP runtime..."\n\
python3 -c "\n\
import torch\n\
device_count = torch.cuda.device_count()\n\
print(f\"Device count: {device_count}\")\n\
if device_count == 0:\n\
    raise RuntimeError(\"No HIP/ROCm devices found by PyTorch\")\n\
for i in range(device_count):\n\
    name = torch.cuda.get_device_name(i)\n\
    print(f\"  Device {i}: {name}\")\n\
print(\"PASS: HIP runtime sees device(s)\")\n\
"\n\
echo ""\n\
\n\
# Step 3: Verify gfx arch matches expected target (gfx942 for MI300X)\n\
echo "[3/4] Checking GPU architecture..."\n\
python3 -c "\n\
import torch\n\
props = torch.cuda.get_device_properties(0)\n\
gcn_arch = props.gcnArchName if hasattr(props, \"gcnArchName\") else \"unknown\"\n\
print(f\"GPU arch: {gcn_arch}\")\n\
if \"gfx942\" not in gcn_arch:\n\
    print(f\"WARNING: Expected gfx942 (MI300X) but got {gcn_arch}\")\n\
else:\n\
    print(\"PASS: GPU architecture is gfx942 as expected\")\n\
"\n\
echo ""\n\
\n\
# Step 4: Run a small tensor operation on GPU to confirm compute works\n\
echo "[4/4] Running GPU compute test..."\n\
python3 -c "\n\
import torch\n\
device = torch.device(\"cuda:0\")\n\
a = torch.randn(256, 256, device=device, dtype=torch.float16)\n\
b = torch.randn(256, 256, device=device, dtype=torch.float16)\n\
c = torch.matmul(a, b)\n\
assert c.shape == (256, 256), f\"Unexpected shape: {c.shape}\"\n\
assert c.device.type == \"cuda\", f\"Result not on GPU: {c.device}\"\n\
# Ensure no NaNs in result\n\
nan_count = torch.isnan(c).sum().item()\n\
assert nan_count == 0, f\"Got {nan_count} NaNs in matmul result\"\n\
print(f\"Matmul result shape: {c.shape}, device: {c.device}, dtype: {c.dtype}\")\n\
print(\"PASS: GPU compute (fp16 matmul) works correctly\")\n\
"\n\
echo ""\n\
\n\
echo "=== All GPU validation checks passed ==="\n\
' > /workspace/validate_gpu.sh && chmod +x /workspace/validate_gpu.sh

# Environment variables
# HIP_VISIBLE_DEVICES: restrict to first GPU by default (override at runtime with -e)
ENV HIP_VISIBLE_DEVICES=0
# PYTORCH_ROCM_ARCH: compile target for MI300X (gfx942)
ENV PYTORCH_ROCM_ARCH=gfx942
# TOKENIZERS_PARALLELISM: disable tokenizer parallelism to avoid deadlocks in forked processes
ENV TOKENIZERS_PARALLELISM=false
# PYTHONUNBUFFERED: ensure real-time log output from Python
ENV PYTHONUNBUFFERED=1
# HF_HOME: HuggingFace cache root — volume-mount at runtime for persistence
ENV HF_HOME=/root/.cache/huggingface
# TRANSFORMERS_CACHE: legacy transformers cache path — volume-mount at runtime
ENV TRANSFORMERS_CACHE=/root/.cache/huggingface/transformers
# NOTE (T002): HSA_OVERRIDE_GFX_VERSION is intentionally NOT set — MI300X gfx942 is natively supported

WORKDIR /workspace

# Copy project source
COPY . /workspace/

CMD ["python", "run_benchmark.py"]
