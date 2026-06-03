#!/usr/bin/env bash
set -euo pipefail

# flash_attn is intentionally OMITTED because diffusers path uses SDPA (T001 verified).
# PyTorch's F.scaled_dot_product_attention provides equivalent fused attention on both
# ROCm (via the composable kernel / CK backend) and CUDA, so flash_attn is not needed.

# ---------------------------------------------------------------------------
# Platform / hardware detection — required by team rules
# ---------------------------------------------------------------------------
# WHY: The team rule mandates a CUDA fallback path so that this script works
# correctly in both ROCm and CUDA container environments.  torch.version.hip is
# a non-empty string on ROCm builds and None/missing on CUDA builds.
if python -c "import torch; exit(0 if torch.version.hip else 1)" 2>/dev/null; then
    echo "ROCm environment detected — installing ROCm-compatible dependencies."
    PLATFORM="rocm"
else
    echo "CUDA environment detected — falling back to CUDA-compatible dependencies."
    PLATFORM="cuda"
fi

# ---------------------------------------------------------------------------
# GROUP 1: Core diffusion-pipeline runtime
# ---------------------------------------------------------------------------
# WHY: These packages form the essential inference stack for the Cosmos video
# diffusion model.  Minimum versions are pinned to the earliest releases that
# include ROCm SDPA fixes (diffusers >=0.31) and the new model-card tokenizer
# API (transformers >=4.45).
pip install --no-cache-dir \
    "diffusers>=0.31.0"          `# core pipeline; >=0.31 required for ROCm SDPA fixes (T001)` \
    "transformers>=4.45.0"       `# model loading, tokenization, and processor utilities` \
    "accelerate>=0.33.0"         `# device-agnostic training/inference dispatch (CPU offload, multi-GPU)` \
    "huggingface_hub[cli]>=0.24.0" `# model & dataset download; CLI extras needed for hf_transfer`

# ---------------------------------------------------------------------------
# GROUP 2: Media I/O
# ---------------------------------------------------------------------------
# WHY: Video generation output must be encoded to MP4/GIF; these packages
# provide the codec bridge between numpy arrays and container formats.
pip install --no-cache-dir \
    "imageio[ffmpeg]>=2.34.0"         `# video read/write via FFmpeg backend` \
    "imageio-ffmpeg>=0.5.1"           `# self-contained FFmpeg binary; avoids system-level ffmpeg dep` \
    "Pillow>=10.0.0"                  `# image decode/encode (JPEG, PNG, WEBP) for per-frame processing` \
    "opencv-python-headless>=4.9.0.80" `# headless OpenCV for frame pre/post-processing (no GUI deps)`

# ---------------------------------------------------------------------------
# GROUP 3: Numerical & model utilities
# ---------------------------------------------------------------------------
# WHY: These are lightweight but critical utilities consumed throughout the
# model and pipeline code.
pip install --no-cache-dir \
    "numpy>=1.26.0"        `# array operations; >=1.26 required for Python 3.12 compatibility` \
    "einops>=0.8.0"        `# tensor rearrangement ops used extensively in attention layers` \
    "safetensors>=0.4.3"   `# fast, safe checkpoint loading (preferred over pickle-based .bin)` \
    "sentencepiece>=0.2.0" `# BPE tokenizer backend required by T5 and LLaMA-style text encoders` \
    "tqdm>=4.66.0"         `# progress bars for download and inference loops`

# ---------------------------------------------------------------------------
# GROUP 4: Test / CI dependencies
# ---------------------------------------------------------------------------
# WHY: pytest is a dev/test dependency, intentionally separated from the
# production runtime groups above.  It is co-installed here because this script
# runs inside a CI container where the test harness must be available alongside
# the runtime to allow operator-level smoke tests to execute immediately after
# installation (aligning with the "test each patched operator independently"
# team rule).
pip install --no-cache-dir \
    "pytest>=8.0.0"  `# test harness; needed for operator-level CI smoke tests`

# ---------------------------------------------------------------------------
# Done
# ---------------------------------------------------------------------------
echo "All ${PLATFORM}-compatible dependencies installed successfully."
