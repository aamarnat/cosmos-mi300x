# Cosmos 2.5 Predict 14B — AMD Instinct MI300X Benchmark

Cosmos 2.5 Predict 14B benchmark on AMD Instinct MI300X via ROCm.

---

## Prerequisites

- **ROCm 6.4+** installed on host
- **Docker 24+** with the compose plugin
- **AMD Instinct MI300X** GPU (192 GB VRAM)
- Model weights — download with the exact command below:

  ```bash
  huggingface-cli download nvidia/Cosmos-2.5-Predict-14B --local-dir ./weights/nvidia/Cosmos-2.5-Predict-14B
  ```

  > **Note:** The model is approximately **42.7 GB**; ensure sufficient disk space before downloading.

---

## Quick Start

```bash
git clone <this-repo> && cd <this-repo>
./run.sh /path/to/weights
```

> **Note:** Run `chmod +x run.sh` if not already executable.

---

## What Each Script Does

| Script | Description | Outputs |
|---|---|---|
| `run.sh` | Orchestrates the full pipeline: pre-flight GPU check, Docker image build, benchmark execution via docker-compose, and final report display. Accepts an optional `WEIGHTS_PATH` argument (default `./weights`). | `cosmos_benchmark_results.md`, `outputs/timing_results.json`, `outputs/output_bf16.mp4`, `outputs/output_fp16.mp4` |
| `docker-compose.yml` | Defines the `cosmos-benchmark` service: exposes `/dev/kfd` and `/dev/dri` for AMD GPU access, sets ROCm environment variables (`HIP_VISIBLE_DEVICES`, `PYTORCH_ROCM_ARCH`, `TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL`), and mounts weights (read-only) and outputs (read-write) volumes. | — |
| `Dockerfile` | Builds the `cosmos-rocm` image from `rocm/pytorch:rocm6.4.4_ubuntu22.04_py3.10_pytorch_release_2.7.1`; installs `ffmpeg`, Python dependencies (`diffusers`, `transformers`, `accelerate`, `safetensors`, etc.), and validates the ROCm/PyTorch installation at build time. | `cosmos-rocm:latest` Docker image |
| `generate_input_image.py` | Creates a synthetic test input image (`assets/ball_on_table.png`) used as the conditioning frame for inference. | `assets/ball_on_table.png` |
| `run_benchmark.py` | Loads the Cosmos 2.5 Predict 14B model, runs inference in both BF16 and FP16 precision with wall-clock timing for each stage (load, preprocess, denoise, postprocess), and writes timing data and output videos. | `outputs/timing_results.json`, `outputs/output_bf16.mp4`, `outputs/output_fp16.mp4` |
| `generate_report.py` | Reads `outputs/timing_results.json` and renders a human-readable Markdown benchmark report (`cosmos_benchmark_results.md`) with per-stage timing tables and system info. | `cosmos_benchmark_results.md` |

---

## Expected Output Files

| File | Description |
|---|---|
| `cosmos_benchmark_results.md` | Markdown benchmark report with per-stage timing for BF16 and FP16 runs, system info, and a summary of the faster precision. |
| `outputs/timing_results.json` | Raw JSON with full timing data, VRAM peaks, system info (GPU, software, host), and per-precision results. |
| `outputs/ball_on_table_*.mp4` | Generated video outputs (e.g. `outputs/output_bf16.mp4`, `outputs/output_fp16.mp4`) — 24-frame world-model predictions conditioned on the synthetic input image. |

---

## Interpreting Timing Results

All timing uses **wall-clock time** (`time.perf_counter`), not CPU time.

| Stage | Explanation |
|---|---|
| **Model loading** | One-time cost dominated by disk read of safetensors checkpoints (~42.7 GB). Repeated runs benefit from OS page-cache warmup. |
| **Preprocessing** | Near-zero — consists of a single PIL resize of the input image to the model's expected resolution. |
| **Denoising** | Main compute cost; scales linearly with `--steps` and with frame count. This is where MI300X GPU utilisation is highest. |
| **Postprocessing** | `ffmpeg` video encode of the decoded frames to MP4; typically < 2 s regardless of frame count. |

**BF16 vs FP16:**
- **BF16** is the officially tested and recommended precision for Cosmos 2.5 Predict 14B.
- **FP16** may be marginally faster on some ops but risks **numerical overflow** on certain layers, producing black frames or NaN outputs. If you observe black/NaN frames, fall back to BF16.

---

## Known Issues on MI300X

1. **`TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL=1` is required** — without it, the Scaled Dot-Product Attention (SDPA) composable-kernel (CK) backend is not activated and performance degrades significantly or errors out.

2. **Do NOT install `flash-attn`** — it fails to compile on ROCm without a CUDA toolkit present. The AOTriton-backed SDPA path (enabled by item 1 above) is the correct ROCm equivalent.

3. **`transformer_engine`, `natten`, and `xformers` are CUDA-only** — they have no ROCm-compatible builds and are excluded from the `Dockerfile`. Do not attempt to install them.

4. **`HF_HOME` and volume mapping** — the container sets `HF_HOME=/workspace/.cache/huggingface`. If you want to reuse a host-side Hugging Face cache across runs, add a volume mapping such as `~/.cache/huggingface:/workspace/.cache/huggingface` in `docker-compose.yml`. By default the cache is ephemeral and discarded when the container exits.

5. **FP16 overflow → black/NaN frames** — if the FP16 run produces a black video or NaN values in `timing_results.json`, this is a known precision overflow issue. Fall back to BF16 (`--dtype bf16`) which is the officially validated precision for this model.
