FROM rocm/pytorch:rocm6.2.3_ubuntu22.04_py3.10_pytorch_release_2.3.0

ENV HSA_OVERRIDE_GFX_VERSION=9.4.2
ENV ROCM_ARCH=gfx942
ENV PYTHONPATH=/workspace:/workspace/Cosmos
ENV DEBIAN_FRONTEND=noninteractive

RUN apt-get update && apt-get install -y --no-install-recommends \
    git=1:2.34.1-1ubuntu1.11 \
    ffmpeg=7:4.4.2-0ubuntu0.22.04.1 \
    libgl1=1.4.0-1 \
    wget=1.21.2-2ubuntu1.1 \
    vim=2:8.2.3995-1ubuntu2.19 \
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

# Cosmos repo pinned to specific commit SHA for full reproducibility.
RUN git clone https://github.com/NVIDIA/Cosmos.git /workspace/Cosmos && \
    cd /workspace/Cosmos && git checkout 1b87f59f435f0f95d52657392617c1f329572f82

COPY cosmos_rocm_shim /workspace/cosmos_rocm_shim
RUN pip install --no-cache-dir -e /workspace/cosmos_rocm_shim

WORKDIR /workspace
COPY entrypoint.sh /workspace/entrypoint.sh
RUN chmod +x /workspace/entrypoint.sh

HEALTHCHECK --interval=60s --timeout=10s --start-period=5s --retries=3 \
    CMD python3 -c "import torch; assert torch.cuda.is_available()" || exit 1

ENTRYPOINT ["/workspace/entrypoint.sh"]
CMD ["bash"]
