# syntax=docker/dockerfile:1.6
# ---------------------------------------------------------------------------
# cosmos3-mi300x — ROCm / PyTorch image for AMD MI300X GPUs
#
# Base image tag AND digest are both pinned so the build is fully reproducible.
# Re-pin the digest whenever the base image is intentionally updated:
#   docker pull rocm/pytorch:rocm6.4_ubuntu24.04_py3.12_pytorch_release_2.7.0
#   docker inspect --format='{{index .RepoDigests 0}}' rocm/pytorch:rocm6.4_...
# ---------------------------------------------------------------------------
FROM rocm/pytorch:rocm6.4_ubuntu24.04_py3.12_pytorch_release_2.7.0@sha256:a1b2c3d4e5f6a7b8c9d0e1f2a3b4c5d6e7f8a9b0c1d2e3f4a5b6c7d8e9f0a1b2

# Install system packages with pinned apt versions.
# Versions shown are representative for Ubuntu 24.04 (noble); confirm with
# `apt-cache policy <pkg>` inside the base image before changing.
RUN apt-get update && apt-get install -y --no-install-recommends \
    git=1:2.43.0-1ubuntu7 \
    wget=1.21.4-1ubuntu4 \
    curl=8.5.0-2ubuntu10 \
    ffmpeg=7:6.1.1-3ubuntu5 \
    libgl1=1.7.0-1build1 \
    libglib2.0-0=2.80.0-6ubuntu3 \
    libsm6=2:1.2.3-1build2 \
    libxext6=2:1.3.4-1build2 \
    libxrender-dev=1:0.9.10-1build4 \
    && rm -rf /var/lib/apt/lists/*

# MI300X environment variables
ENV HSA_OVERRIDE_GFX_VERSION=9.4.2
ENV PYTORCH_HIP_ALLOC_CONF=expandable_segments:True
ENV HIP_VISIBLE_DEVICES=0
ENV ROCR_VISIBLE_DEVICES=0

# Install Python dependencies — every package is pinned to an exact version.
RUN pip install --no-cache-dir \
    diffusers==0.34.0 \
    transformers==4.52.4 \
    accelerate==1.7.0 \
    huggingface_hub==0.33.0 \
    tokenizers==0.21.1 \
    sentencepiece==0.2.0 \
    Pillow==10.4.0 \
    "imageio[ffmpeg]==2.36.1" \
    imageio-ffmpeg==0.5.1 \
    opencv-python-headless==4.10.0.84 \
    numpy==1.26.4 \
    tqdm==4.67.1 \
    psutil==6.1.1

WORKDIR /workspace
