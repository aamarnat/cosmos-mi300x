# Cosmos-Predict2.5-14B on AMD Instinct MI300X

[![ROCm](https://img.shields.io/badge/ROCm-7.2.4-red?logo=amd&logoColor=white)](https://rocm.docs.amd.com/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.10-ee4c2c?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Diffusers](https://img.shields.io/badge/🤗%20Diffusers-latest-yellow)](https://huggingface.co/docs/diffusers)
[![Docker](https://img.shields.io/badge/Docker-24%2B-2496ED?logo=docker&logoColor=white)](https://www.docker.com/)
[![License](https://img.shields.io/badge/License-Apache%202.0-blue.svg)](LICENSE)

---

## Overview

This repository benchmarks **NVIDIA's Cosmos-Predict2.5-14B** image-to-video diffusion model on **AMD Instinct MI300X** GPUs using the [HuggingFace Diffusers](https://huggingface.co/docs/diffusers) pipeline.

Key highlights:

- **Model**: `nvidia/Cosmos-Predict2.5-14B` — a 14-billion parameter video-generation DiT (Diffusion Transformer) that takes a conditioning image and generates temporally coherent MP4 video output.
- **Framework**: HuggingFace Diffusers abstracts away CUDA-specific calls, enabling the model to run via PyTorch's HIP backend on AMD hardware with minimal code changes.
- **Precision sweep**: The benchmark measures and compares end-to-end inference timing under **FP16** and **BF16** precision, capturing latency and throughput for each mode.
- **Output**: Each run produces `.mp4` video clips, a `timings.json` summary file, and a human-readable `cosmos_benchmark_results.md` report.
- **Target hardware**: The MI300X's **192 GB HBM3 VRAM** is large enough to hold the full 14B-parameter model in memory without offloading, making it an ideal platform for large video-generation workloads.

---

## Prerequisites

Before running the benchmark, ensure the following are in place:

- **AMD Instinct MI300X GPU (192 GB HBM3)** — the benchmark is tuned and validated for this SKU.
- **ROCm 7.2.4+ host driver installed** — the kernel-mode KFD driver and user-space ROCm stack must be present on the host OS.
- **Docker Engine 24+** with GPU device access — Docker is used to provide a reproducible, isolated runtime environment (`--device=/dev/kfd --device=/dev/dri`).
- **~35 GB disk space** for the model weights directory (`nvidia/Cosmos-Predict2.5-14B`).
- **~192 GB VRAM available** — the model loads its full-precision parameters into GPU memory; no other large processes should occupy the GPU at inference time.
- **HuggingFace account** with access granted to [`nvidia/Cosmos-Predict2.5-14B`](https://huggingface.co/nvidia/Cosmos-Predict2.5-14B) — accept the model license on the model card page and authenticate via `huggingface-cli login`.

---

## Quick Start

### 1. Clone this repository

```bash
git clone <your-repo-url> cosmos-mi300x
cd cosmos-mi300x
```

### 2. Download the model weights

```bash
huggingface-cli download nvidia/Cosmos-Predict2.5-14B \
    --local-dir ./models/Cosmos-Predict2.5-14B
```

> **Note**: You must be logged in (`huggingface-cli login`) and have accepted the model's license agreement on huggingface.co before this will succeed.

### 3. Run the benchmark

```bash
./run_benchmark.sh --model-dir ./models/Cosmos-Predict2.5-14B
```

Additional flags:

```bash
# Run only FP16 precision
./run_benchmark.sh --model-dir ./models/Cosmos-Predict2.5-14B --precision fp16

# Override the output directory
./run_benchmark.sh --model-dir ./models/Cosmos-Predict2.5-14B --output-dir /data/cosmos-out

# Build the Docker image without running inference
./run_benchmark.sh --build-only

# Skip the Docker image build (use an existing image)
./run_benchmark.sh --model-dir ./models/Cosmos-Predict2.5-14B --skip-build
```

### 4. View results

```bash
cat cosmos_benchmark_results.md
```

### `make` alternative

A `Makefile` wraps the most common operations for convenience:

```bash
make build          # Build the Docker image
make run            # Run the full benchmark (both precisions)
make run-fp16       # Run FP16 only
make run-bf16       # Run BF16 only
make report         # Re-generate the markdown report from timings.json
make clean          # Remove generated output files
```

---

## Repository Structure

```
cosmos-mi300x/
├── Dockerfile                        # ROCm 7.2.4 + PyTorch 2.10 + Diffusers image
├── docker-compose.yml                # Compose service with /dev/kfd and /dev/dri mounts
├── Makefile                          # Convenience targets (build, run, report, clean)
├── run_benchmark.sh                  # Main entry-point script (build → run → report)
├── README.md                         # This file
├── requirements.txt                  # Python package pinnings
├── scripts/
│   ├── __init__.py
│   ├── generate_input_image.py       # Generates the synthetic PNG conditioning image
│   ├── run_inference.py              # Core inference script (Diffusers pipeline)
│   └── generate_report.py           # Parses timings.json → cosmos_benchmark_results.md
├── input/                            # Generated input images (gitignored)
├── output/                           # Inference outputs: MP4s, timings.json (gitignored)
└── models/                           # Downloaded HuggingFace model weights (gitignored)
```

---

## Architecture

### Pipeline Overview

The benchmark exercises a standard Latent Diffusion / DiT image-to-video pipeline. Each input image is encoded into a compressed latent space, iteratively denoised by the 14B-parameter Diffusion Transformer, then decoded back to pixel-space video frames:

```
┌─────────────┐    ┌──────────────┐    ┌─────────────┐    ┌──────────────┐    ┌─────────┐
│ Input Image │───▶│ VAE Encoder  │───▶│ DiT Denoise │───▶│ VAE Decoder  │───▶│ MP4 Out │
│ (PIL/PNG)   │    │ (latent enc) │    │ (14B params)│    │ (frame dec)  │    │ (video) │
└─────────────┘    └──────────────┘    └─────────────┘    └──────────────┘    └─────────┘
```

**Stage-by-stage breakdown:**

| Stage | Component | Description |
|---|---|---|
| **Input Image** | `generate_input_image.py` | Produces a synthetic 1280×720 PNG (or accepts a user-provided image) to serve as the first-frame conditioning signal. |
| **VAE Encoder** | `CausalVideoVAE` | Compresses the input image (and optional context frames) into a compact 4D latent tensor. This dramatically reduces the spatial dimensionality that the DiT must process. |
| **DiT Denoiser** | `CosmosTransformer3DModel` (14B) | A 3D Diffusion Transformer that iteratively refines a noisy latent video over `N` inference steps. This is the compute-dominant stage, accounting for the vast majority of inference time and VRAM usage. |
| **VAE Decoder** | `CausalVideoVAE` | Decodes the clean latent tensor back to full-resolution pixel-space video frames (typically 24 frames at 1280×704). |
| **MP4 Output** | `imageio` / `torchvision` | Encodes decoded frames into an H.264 MP4 file saved to the `output/` directory. Timing metadata is written to `timings.json`. |

---

## ROCm Compatibility

### Why Diffusers instead of NVIDIA's native Cosmos repo?

NVIDIA's upstream [cosmos](https://github.com/NVIDIA/Cosmos) repository uses CUDA-specific custom kernels and flash-attention implementations that do not compile or run on AMD hardware. The HuggingFace **Diffusers** integration of Cosmos-Predict2.5 is architecture-agnostic: it relies exclusively on standard PyTorch operators, which are transparently routed through **PyTorch's HIP backend** (ROCm's CUDA-compatibility layer) at runtime. This means zero source-code changes are required to run on MI300X.

### Environment Variables

The following environment variables are set inside the Docker container (and optionally on the host) to ensure correct ROCm behaviour:

| Variable | Value | Purpose |
|---|---|---|
| `HSA_OVERRIDE_GFX_VERSION` | `9.4.2` | Instructs the ROCm HSA runtime to identify the MI300X as `gfx942`. Some pre-compiled ROCm libraries ship `gfx942` bitcode; overriding ensures they are selected rather than falling back to a slower generic path. |
| `HIP_VISIBLE_DEVICES` | `0` | Restricts HIP/ROCm to a single GPU device (device index 0). Equivalent to `CUDA_VISIBLE_DEVICES` on NVIDIA systems. Set to a comma-separated list (e.g., `0,1`) if multi-GPU inference is desired. |
| `PYTORCH_HIP_ALLOC_CONF` | `garbage_collection_threshold:0.8,max_split_size_mb:512` | Tunes the caching memory allocator. Lowering `max_split_size_mb` reduces fragmentation when allocating many medium-sized tensors; the GC threshold triggers earlier reclamation of cached blocks. |
| `TOKENIZERS_PARALLELISM` | `false` | Suppresses a HuggingFace tokenizer warning about parallelism conflicting with forked processes inside the container. |
| `HF_HOME` | `/workspace/.cache/huggingface` | Redirects the HuggingFace cache (tokenizer configs, model cards) to a predictable path inside the container volume, avoiding repeated downloads across runs. |

---

## Configuration

### `scripts/run_inference.py` CLI Arguments

| Argument | Default | Description |
|---|---|---|
| `--model-id` | `/workspace/weights/cosmos-predict2-5` | HuggingFace model ID (e.g., `nvidia/Cosmos-Predict2.5-14B`) or absolute local path to the downloaded weights directory. |
| `--input-image` | `/workspace/input/input_ball_on_table.png` | Path to the conditioning PNG/JPEG image that anchors the first frame of the generated video. |
| `--output-dir` | `/workspace/output` | Directory where MP4 video files and `timings.json` are written. Created automatically if it does not exist. |
| `--num-frames` | `24` | Number of video frames to generate. Higher values increase VRAM usage and inference time linearly with the DiT sequence length. |
| `--num-inference-steps` | `35` | Number of diffusion denoising steps. More steps generally improve quality at the cost of proportionally longer runtime. |
| `--precision` | `both` | Compute precision to benchmark. Choices: `fp16`, `bf16`, or `both` (runs inference twice, once per dtype). |
| `--guidance-scale` | `7.0` | Classifier-free guidance scale. Higher values push outputs closer to the text/image conditioning signal but may reduce diversity. |
| `--fps` | `24` | Frame rate of the output MP4 file. Does not affect the number of generated frames; only the playback speed. |
| `--seed` | `42` | Random seed for the noise initialisation. Fix this value across runs to obtain reproducible outputs. |

### `run_benchmark.sh` Flags

| Flag | Default | Description |
|---|---|---|
| `--model-dir PATH` | *(required)* | Host-side path to the downloaded model weights. Bind-mounted into the container at `/workspace/weights/cosmos-predict2-5`. |
| `--output-dir PATH` | `./output` | Host-side output directory. Bind-mounted into the container at `/workspace/output`. |
| `--precision MODE` | `both` | Passed through directly to `run_inference.py`. Choices: `fp16`, `bf16`, `both`. |
| `--build-only` | `false` | Build the Docker image and exit immediately, without running inference. Useful for pre-caching the image. |
| `--skip-build` | `false` | Skip the `docker build` step and use whichever image is already present locally. Speeds up repeated runs during development. |

---

## Troubleshooting

### `/dev/kfd` not found

**Symptom**: Container exits immediately with `No such file or directory: /dev/kfd` or `HSA_STATUS_ERROR_OPEN_FAILED`.

**Fix**: The ROCm kernel-mode driver is not installed on the host.

```bash
# Ubuntu / Debian
sudo apt install rocm-dkms

# RHEL / SLES — use the AMD ROCm installer:
# https://rocm.docs.amd.com/projects/install-on-linux/en/latest/
```

Reboot after installation and verify with `ls -la /dev/kfd`.

---

### Out-of-Memory (OOM) errors

**Symptom**: `torch.cuda.OutOfMemoryError` or `HIP out of memory` during model loading or inference.

**Fixes**:
1. Confirm `HIP_VISIBLE_DEVICES=0` is set and points to an uncontested MI300X.
2. Run `rocm-smi` to check current VRAM utilisation — terminate any other GPU processes.
3. Verify only a single precision mode is active during the run (`--precision fp16` instead of `both`) to reduce peak memory overlap.
4. Ensure the host system is not using the GPU for display output (headless server mode).

---

### `rocm-smi` not installed

**Symptom**: `command not found: rocm-smi` when trying to inspect GPU state.

**Fix**:

```bash
# Ubuntu / Debian
sudo apt install rocm-smi-lib

# Verify
rocm-smi --showmeminfo vram
```

---

### Model download fails

**Symptom**: `huggingface-cli download` exits with a 401 or 403 HTTP error.

**Fixes**:
1. Log in to HuggingFace: `huggingface-cli login` (paste your User Access Token).
2. Visit [https://huggingface.co/nvidia/Cosmos-Predict2.5-14B](https://huggingface.co/nvidia/Cosmos-Predict2.5-14B) and accept the license agreement while logged in.
3. If behind a corporate proxy, set `HTTPS_PROXY` before running the CLI.

---

### Permission denied on `/dev/kfd` or `/dev/dri`

**Symptom**: `PermissionError: [Errno 13] Permission denied: '/dev/kfd'` inside or outside the container.

**Fix**: Add your user to the `video` and `render` groups, then log out and back in:

```bash
sudo usermod -aG video,render $USER
# Log out and back in (or: newgrp render)
```

---

### Slow Docker image build

**Symptom**: `docker build` hangs for 20–40 minutes at the `flash-attention` or `triton` compilation step.

**Expected behaviour**: This is normal. `flash-attn` must be compiled from source against the ROCm headers inside the container. On a fast machine (>32 CPU cores) this takes ~20 minutes; on a slower machine it can take up to 40 minutes. The compiled `.so` is cached in the Docker layer, so subsequent builds (without `--no-cache`) are instantaneous.

---

## Expected Results

> ⚠️ Actual timings depend on hardware revision, ROCm driver version, thermal throttling state, and ambient GPU activity. Results below are indicative and not a guarantee of performance on any specific system.

### What the benchmark produces

| Output File | Description |
|---|---|
| `output/cosmos_fp16_seed42.mp4` | Generated video clip in FP16 precision |
| `output/cosmos_bf16_seed42.mp4` | Generated video clip in BF16 precision |
| `output/timings.json` | Machine-readable JSON with per-run latency breakdown (load time, first-frame latency, total inference time, frames-per-second) |
| `cosmos_benchmark_results.md` | Human-readable markdown report summarising both precision modes, system info, and key metrics |

### Performance expectations on MI300X

- **VRAM headroom**: The MI300X's 192 GB HBM3 capacity is sufficient to hold the entire 14B-parameter model in FP16 or BF16 without CPU offloading or quantisation. OOM errors should not occur in a clean environment.
- **FP16 vs BF16**: Both dtypes occupy the same memory footprint (2 bytes/parameter). BF16 may show marginally different throughput due to differing hardware ALU paths on MI300X; the benchmark captures and reports both.
- **Typical throughput**: End-to-end inference for a 24-frame, 1280×704 clip at 35 denoising steps is expected to complete in the range of several minutes on MI300X, depending on driver and thermal state. Refer to the generated `timings.json` and `cosmos_benchmark_results.md` for the exact measured values on your system.
- **Video quality**: Both precision modes should produce visually coherent, temporally smooth video. Minor floating-point differences between FP16 and BF16 outputs are expected but not perceptible to the human eye at typical viewing frame rates.
