FROM rocm/pytorch:rocm7.2.4_ubuntu24.04_py3.12_pytorch_release_2.10.0

RUN apt-get update && apt-get install -y \
    ffmpeg \
    libgl1 \
    libglib2.0-0 \
    libsm6 \
    libxext6 \
    libxrender-dev \
    git \
    git-lfs \
    wget \
    curl \
    ca-certificates \
    && rm -rf /var/lib/apt/lists/*

ENV HIP_VISIBLE_DEVICES=0
ENV HSA_OVERRIDE_GFX_VERSION=9.4.2
ENV PYTORCH_HIP_ALLOC_CONF=garbage_collection_threshold:0.8,max_split_size_mb:512
ENV TOKENIZERS_PARALLELISM=false
ENV TRANSFORMERS_VERBOSITY=error
ENV DIFFUSERS_VERBOSITY=error
ENV HF_HOME=/workspace/hf_cache
ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1

RUN pip install --upgrade pip setuptools wheel

RUN pip install ninja && \
    pip install --no-build-isolation git+https://github.com/ROCm/flash-attention.git@v2.8.4.1-cktile

RUN pip install \
    diffusers>=0.33.0 \
    transformers>=4.51.0 \
    accelerate>=1.6.0 \
    huggingface_hub>=0.28.0 \
    safetensors>=0.4.0 \
    tokenizers>=0.21.0

RUN pip install \
    "imageio[ffmpeg]>=2.34.0" \
    imageio-ffmpeg>=0.5.0 \
    Pillow>=10.0.0 \
    opencv-python-headless>=4.9.0 \
    av>=12.0.0

RUN git clone https://github.com/nvidia-cosmos/cosmos-predict2.5 /workspace/cosmos-predict2.5 \
    && cd /workspace/cosmos-predict2.5 \
    && git checkout 441b89740d91922737008a61e7f71407d47944e7 \
    && pip install --no-deps -e .

RUN pip install \
    einops \
    timm \
    omegaconf \
    hydra-core \
    scipy \
    tqdm \
    pydantic \
    loguru

WORKDIR /workspace
CMD ["bash"]
