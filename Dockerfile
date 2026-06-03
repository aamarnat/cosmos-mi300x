FROM rocm/pytorch:rocm6.4.4_ubuntu22.04_py3.10_pytorch_release_2.7.1

# Target AMD GPU architecture (MI300X)
ENV PYTORCH_ROCM_ARCH=gfx942
# Expose only the first GPU to the container
ENV HIP_VISIBLE_DEVICES=0
# Disable tokenizer parallelism to avoid deadlocks in forked processes
ENV TOKENIZERS_PARALLELISM=false
# Suppress non-critical advisory warnings from HuggingFace Transformers
ENV TRANSFORMERS_NO_ADVISORY_WARNINGS=1
# Enables composable kernel flash attention backend on ROCm
ENV TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL=1

RUN apt-get update && apt-get install -y --no-install-recommends \
    ffmpeg=7:4.4.2-0ubuntu0.22.04.1 \
    libgl1=1.4.0-1 \
    libglib2.0-0=2.72.4-0ubuntu2 \
    git=1:2.34.1-1ubuntu1.12 \
    wget=1.21.2-2ubuntu1 \
    curl=7.81.0-1ubuntu1.16 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /workspace

RUN pip install --no-cache-dir \
    transformers==4.51.0 \
    diffusers==0.33.0 \
    accelerate==1.6.0 \
    huggingface_hub==0.28.0 \
    safetensors==0.4.0 \
    Pillow==10.0.0 \
    opencv-python-headless==4.8.0.76 \
    imageio==2.33.0 \
    imageio-ffmpeg==0.4.9 \
    av==12.0.0 \
    tqdm==4.66.0 \
    numpy==1.24.0 \
    psutil==5.9.0

RUN python -c "import torch; assert torch.cuda.is_available(), 'ROCm not visible'; print('torch', torch.__version__); import diffusers; print('diffusers', diffusers.__version__); import transformers; print('transformers', transformers.__version__)"
