FROM rocm/pytorch:rocm6.2.3_ubuntu22.04_py3.10_pytorch_release_2.3.0

ENV HSA_OVERRIDE_GFX_VERSION=9.4.2
ENV ROCM_ARCH=gfx942
ENV PYTHONPATH=/workspace:/workspace/Cosmos
ENV DEBIAN_FRONTEND=noninteractive

RUN apt-get update && apt-get install -y --no-install-recommends \
    git=1:2.34.1-1ubuntu1* \
    ffmpeg \
    libgl1 \
    wget \
    vim \
    && rm -rf /var/lib/apt/lists/*

RUN pip install --no-cache-dir \
    numpy==1.26.4 \
    pillow==10.3.0 \
    "imageio[ffmpeg]==2.34.0" \
    einops==0.7.0 \
    omegaconf==2.3.0 \
    tqdm==4.66.4 \
    safetensors==0.4.3 \
    huggingface_hub==0.23.4 \
    tokenizers==0.19.1 \
    transformers==4.41.2 \
    accelerate==0.30.0 \
    opencv-python-headless==4.9.0.80

# Cosmos repo cloned at HEAD of main. Pin to specific commit for full reproducibility.
# TODO: Replace with exact SHA after first successful build.
RUN git clone https://github.com/NVIDIA/Cosmos.git /workspace/Cosmos

COPY cosmos_rocm_shim /workspace/cosmos_rocm_shim
RUN pip install --no-cache-dir -e /workspace/cosmos_rocm_shim

WORKDIR /workspace
COPY entrypoint.sh /workspace/entrypoint.sh
RUN chmod +x /workspace/entrypoint.sh
ENTRYPOINT ["/workspace/entrypoint.sh"]
CMD ["bash"]
