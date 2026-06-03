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

# Python dependencies
# NOTE: do NOT install flash_attn — diffusers path uses SDPA natively (T001 confirmed)
# NOTE: do NOT install bitsandbytes — not needed for fp16/bf16 inference
RUN pip install --no-cache-dir \
    "diffusers>=0.31.0" \
    "transformers>=4.45.0" \
    "accelerate>=0.33.0" \
    "huggingface_hub[cli]>=0.24.0" \
    "imageio[ffmpeg]>=2.34.0" \
    "imageio-ffmpeg>=0.5.1" \
    "Pillow>=10.0.0" \
    "opencv-python-headless>=4.9.0.80" \
    "numpy>=1.26.0" \
    "scipy>=1.13.0" \
    "einops>=0.8.0" \
    "safetensors>=0.4.3" \
    "sentencepiece>=0.2.0" \
    "tokenizers>=0.19.0" \
    "pytest>=8.0.0" \
    "tqdm>=4.66.0"

# Environment variables (T002: HSA_OVERRIDE_GFX_VERSION NOT needed for MI300X gfx942)
ENV HIP_VISIBLE_DEVICES=0
ENV PYTORCH_ROCM_ARCH=gfx942
ENV TOKENIZERS_PARALLELISM=false
ENV PYTHONUNBUFFERED=1
# HuggingFace cache — will be volume-mounted at runtime
ENV HF_HOME=/root/.cache/huggingface
ENV TRANSFORMERS_CACHE=/root/.cache/huggingface/transformers

WORKDIR /workspace

# Copy project source
COPY . /workspace/

CMD ["python", "run_benchmark.py"]
