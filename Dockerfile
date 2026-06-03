FROM rocm/pytorch:rocm7.2.4_ubuntu24.04_py3.12_pytorch_release_2.9.1

# System packages
RUN apt-get update && apt-get install -y --no-install-recommends \
    ffmpeg git wget curl ca-certificates \
    libgl1-mesa-glx libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

# Python dependencies — exact versions
RUN pip install --no-cache-dir \
    diffusers==0.33.1 \
    transformers==4.52.4 \
    accelerate==1.7.0 \
    huggingface_hub==0.32.3 \
    imageio==2.37.0 \
    imageio-ffmpeg==0.6.0 \
    opencv-python-headless==4.11.0.86 \
    Pillow==11.2.1 \
    numpy==2.2.6 \
    tqdm==4.67.1 \
    sentencepiece==0.2.0 \
    tokenizers==0.21.1

WORKDIR /workspace
RUN mkdir -p /workspace/inputs /workspace/outputs /workspace/scripts /workspace/models

COPY scripts/ /workspace/scripts/

ENV HIP_VISIBLE_DEVICES=0
ENV PYTORCH_HIP_ALLOC_CONF=expandable_segments:True
ENV TOKENIZERS_PARALLELISM=false

CMD ["python", "/workspace/scripts/run_inference.py"]
