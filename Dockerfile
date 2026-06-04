FROM rocm/pytorch:rocm7.2_ubuntu22.04_py3.10_pytorch_release_2.10.0

# --- Required env vars for MI300X (gfx942) ---
# HSA_OVERRIDE_GFX_VERSION: Forces the HSA runtime to report gfx942 ISA,
#   needed when the driver enumerates the GPU under a generic gfx94x ID.
# PYTORCH_ROCM_ARCH: Tells PyTorch JIT/hipify which GPU arch to target.
# PYTORCH_HIP_ALLOC_CONF: expandable_segments avoids HIP OOM fragmentation
#   on large-VRAM MI300X (192 GB HBM3).
# TORCH_BLAS_PREFER_HIPBLASLT: Prefer hipBLASLt over rocBLAS for eligible GEMMs;
#   can be faster on gfx942.
# HIP_VISIBLE_DEVICES: Default to first GPU; override at runtime with -e.
# HF_HOME / TRANSFORMERS_CACHE / DIFFUSERS_CACHE: All point at the same
#   Docker-volume mount path so model weights survive container restarts.
ENV HSA_OVERRIDE_GFX_VERSION=9.4.2 \
    PYTORCH_ROCM_ARCH=gfx942 \
    PYTORCH_HIP_ALLOC_CONF=expandable_segments:True \
    TORCH_BLAS_PREFER_HIPBLASLT=1 \
    HIP_VISIBLE_DEVICES=0 \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    HF_HOME=/models/hf_cache \
    TRANSFORMERS_CACHE=/models/hf_cache \
    DIFFUSERS_CACHE=/models/hf_cache

# System deps: ffmpeg is required by imageio-ffmpeg for video I/O
RUN apt-get update && apt-get install -y --no-install-recommends \
    ffmpeg \
    git \
    wget \
    && rm -rf /var/lib/apt/lists/*

# Python deps — single layer, all versions pinned exactly.
#
# IMPORTANT exclusions (planner findings):
#   - The NVIDIA TE (Transformer Engine) package is NOT installed: zero ROCm support.
#   - The FA (Flash Attention) package is NOT installed from PyPI: CUDA-only wheels.
#     We rely on torch.nn.functional.scaled_dot_product_attention (SDPA)
#     which diffusers dispatches to automatically.
RUN pip install --no-cache-dir \
    diffusers==0.33.1 \
    transformers==4.51.3 \
    accelerate==1.6.0 \
    huggingface_hub==0.30.2 \
    tokenizers==0.21.1 \
    sentencepiece==0.2.0 \
    imageio==2.37.0 \
    imageio-ffmpeg==0.6.0 \
    Pillow==11.2.1 \
    numpy==1.26.4 \
    tqdm==4.67.1 \
    einops==0.8.1 \
    omegaconf==2.3.0 \
    decord==0.6.0

# Clone the Cosmos Predict 2.5 repo at a known location.
# We clone (not pip install) so that ROCm compatibility patches can be
# applied in-place by the files copied below.
RUN git clone https://github.com/nvidia-cosmos/cosmos-predict2.5 /workspace/cosmos-predict2.5 \
    && cd /workspace/cosmos-predict2.5 && git checkout 441b89740d91922737008a61e7f71407d47944e7

WORKDIR /workspace

# Copy our ROCm compatibility shim, inference scripts, and sample inputs.
COPY cosmos_rocm_patches/ /workspace/cosmos_rocm_patches/
COPY scripts/ /workspace/scripts/
COPY inputs/ /workspace/inputs/

# REQUIRE_GPU build-arg: controls whether the build fails when no GPU is visible.
#   REQUIRE_GPU=0 (default) — prints GPU info but continues regardless; safe for
#     GPU-less CI hosts where --device flags cannot be passed to docker build.
#   REQUIRE_GPU=1 — build fails immediately if PyTorch cannot see any ROCm/HIP
#     GPU; use this on GPU-provisioned build hosts to enforce device availability.
ARG REQUIRE_GPU=0
ENV REQUIRE_GPU=${REQUIRE_GPU}

# Build-time GPU visibility validation.
# Exits non-zero (failing the build) when REQUIRE_GPU=1 and no GPU is found.
RUN python -c "
import torch, sys, os
available = torch.cuda.is_available()
count = torch.cuda.device_count()
print(f'ROCm available: {available}, GPU count: {count}')
if os.environ.get('REQUIRE_GPU', '0') == '1' and not available:
    sys.exit('ERROR: REQUIRE_GPU=1 but no GPU is visible to PyTorch')
"

# Healthcheck: verify that at least one AMD GPU is visible via HIP/ROCm
# through PyTorch's CUDA-compat API.  Runs every 30 s after a 10 s grace
# period; the container is marked unhealthy after 3 consecutive failures.
HEALTHCHECK --interval=30s --timeout=30s --start-period=10s --retries=3 \
    CMD python -c "import torch; assert torch.cuda.is_available(), 'No GPU'; print('GPU OK:', torch.cuda.get_device_name(0))"

CMD ["/bin/bash"]
