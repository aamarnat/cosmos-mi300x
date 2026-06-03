#!/usr/bin/env bash
set -euo pipefail

# flash_attn is intentionally OMITTED because diffusers path uses SDPA (T001 verified).

pip install --no-cache-dir \
    "diffusers>=0.31.0" \
    "transformers>=4.45.0" \
    "accelerate>=0.33.0" \
    "huggingface_hub[cli]>=0.24.0" \
    "imageio[ffmpeg]>=2.34.0" \
    "imageio-ffmpeg>=0.5.1" \
    "Pillow>=10.0.0" \
    "opencv-python-headless>=4.9.0.80" \
    "numpy>=1.26.0" \
    "einops>=0.8.0" \
    "safetensors>=0.4.3" \
    "sentencepiece>=0.2.0" \
    "tqdm>=4.66.0" \
    "pytest>=8.0.0"

echo "All ROCm-compatible dependencies installed successfully."
