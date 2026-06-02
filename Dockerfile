FROM rocm/pytorch:rocm6.4_ubuntu24.04_py3.12_pytorch_release_2.7.0

# Install system dependencies
RUN apt-get update && apt-get install -y \
    git \
    wget \
    curl \
    ffmpeg \
    libgl1 \
    libglib2.0-0 \
    libsm6 \
    libxext6 \
    libxrender-dev \
    && rm -rf /var/lib/apt/lists/*

# MI300X environment variables
ENV HSA_OVERRIDE_GFX_VERSION=9.4.2
ENV PYTORCH_HIP_ALLOC_CONF=expandable_segments:True
ENV HIP_VISIBLE_DEVICES=0
ENV ROCR_VISIBLE_DEVICES=0

# Install pinned Python dependencies
# No flash_attn, no TransformerEngine, no apex
RUN pip install --no-cache-dir \
    diffusers==0.34.0 \
    transformers==4.52.4 \
    accelerate==1.7.0 \
    huggingface_hub==0.33.0 \
    tokenizers \
    sentencepiece \
    Pillow \
    "imageio[ffmpeg]" \
    imageio-ffmpeg \
    opencv-python-headless \
    numpy \
    tqdm \
    psutil

WORKDIR /workspace
