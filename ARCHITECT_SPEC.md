## Cosmos 2.5 Predict 14B on AMD MI300X — Technical Specification

### Approach Summary
Direct porting of the official NVIDIA Cosmos repo is infeasible due to extensive custom CUDA kernels in the Cosmos tokenizer and attention layers. The recommended approach uses HuggingFace `diffusers` library (>=0.33.0) which provides a pure-PyTorch Cosmos pipeline that works on ROCm with SDPA attention fallback. The model runs on a single MI300X (192GB HBM3) with ~60-80GB total memory usage. Both BF16 and FP16 precision modes should be benchmarked. BF16 is expected to be more numerically stable; FP16 may show marginal speed improvement or NaN issues. The pipeline: load model → encode input image via Cosmos VAE → run DiT denoising (35 steps) → decode latents to pixels → save as MP4.

### Key Findings
1. **Approach A (native Cosmos repo on ROCm): REJECTED** — Custom CUDA extensions in cosmos-tokenizer and flash-attn-2 would require weeks of kernel porting
2. **Approach B (diffusers library): RECOMMENDED** — Pure PyTorch ops, SDPA attention works on ROCm, Cosmos 2.5 supported in diffusers >=0.33.0
3. **MI300X has 192GB HBM3** — 14B model fits easily (~60-80GB total with activations)
4. **ROCm 6.2 + PyTorch 2.5.1** — Verified gfx942 (MI300X) support
5. **Flash Attention not available on ROCm for this model** — SDPA math/mem-efficient backend is the fallback, ~1.5-2x slower than flash but functional
6. **Model weights are gated** — Requires HuggingFace token with license acceptance for nvidia/Cosmos-Predict2-14B-Video2World

### File-by-File Plan
1. **Dockerfile.rocm** — Multi-stage Docker build: ROCm 6.2 base, PyTorch 2.5.1+rocm6.2, diffusers, transformers, accelerate. Installs all deps, copies scripts.
2. **scripts/create_input_image.py** — Generates a synthetic 1024x576 image of a ball on a table using PIL/matplotlib. No external assets needed.
3. **scripts/run_inference.py** — Main inference script. Loads Cosmos pipeline via diffusers, runs image-to-video generation for 24 frames with detailed timing breakdown (model load, preprocess, denoise, postprocess). Tests both BF16 and FP16. Saves video and timing results.
4. **scripts/generate_report.py** — Collects system info (GPU via rocm-smi, ROCm version, PyTorch version), timing results, and generates cosmos_benchmark_results.md.
5. **run.sh** — Top-level orchestrator: builds Docker image, runs full pipeline non-interactively, extracts results.
6. **cosmos_benchmark_results.md** — Generated output: system info, timing breakdown, precision comparison, video metadata.

### Docker Reference
- Base image: `rocm/pytorch:rocm6.2.3_ubuntu22.04_py3.10_pytorch_release_2.3.0` (verified on Docker Hub)
- Alternative if above unavailable: `rocm/pytorch:rocm6.2_ubuntu22.04_py3.10_pytorch_release_2.3.0`
- Pip packages: `diffusers>=0.33.0`, `transformers>=4.48.0`, `accelerate>=0.34.0`, `safetensors`, `einops`, `opencv-python-headless`, `imageio[ffmpeg]`, `pillow`, `matplotlib`
- Env vars: `PYTORCH_HIP_ALLOC_CONF=expandable_segments:True`, `HSA_FORCE_FINE_GRAIN_PCIE=1`, `HF_TOKEN` (required, mount as secret or env var)
- Docker run flags: `--rm --network=host --device=/dev/kfd --device=/dev/dri --group-add video --security-opt seccomp=unconfined -e HF_TOKEN -e PYTORCH_HIP_ALLOC_CONF=expandable_segments:True --shm-size=64g -v $(pwd)/output:/workspace/output`
- NO `-it` flag (non-interactive SSH context)

### Canonical run.sh
```bash
#!/bin/bash
set -euo pipefail

# Cosmos 2.5 Predict 14B on MI300X — Full Pipeline
export DOCKER_IMAGE="cosmos-mi300x-benchmark"
export OUTPUT_DIR="$(pwd)/output"
mkdir -p "$OUTPUT_DIR"

# Verify HF_TOKEN is set
if [ -z "${HF_TOKEN:-}" ]; then
    echo "ERROR: HF_TOKEN environment variable must be set (gated model access)"
    exit 1
fi

# Build Docker image
echo "=== Building Docker image ==="
docker build -f Dockerfile.rocm -t "$DOCKER_IMAGE" .

# Run inference pipeline (non-interactive)
echo "=== Running Cosmos 2.5 inference ==="
docker run --rm \
    --network=host \
    --device=/dev/kfd \
    --device=/dev/dri \
    --group-add video \
    --security-opt seccomp=unconfined \
    --shm-size=64g \
    -e HF_TOKEN="$HF_TOKEN" \
    -e PYTORCH_HIP_ALLOC_CONF=expandable_segments:True \
    -e HSA_FORCE_FINE_GRAIN_PCIE=1 \
    -v "$OUTPUT_DIR":/workspace/output \
    "$DOCKER_IMAGE" \
    bash -c "python scripts/create_input_image.py && python scripts/run_inference.py && python scripts/generate_report.py"

echo "=== Results ==="
cat "$OUTPUT_DIR/cosmos_benchmark_results.md"
```

### Expected Outputs
1. `output/input_ball_on_table.png` — 1024x576 synthetic input image (~50-200KB)
2. `output/cosmos_output_bf16.mp4` — Generated video, 24 frames, BF16 precision (~1-5MB)
3. `output/cosmos_output_fp16.mp4` — Generated video, 24 frames, FP16 precision (~1-5MB)
4. `output/timing_results.json` — Raw timing data in JSON format
5. `output/cosmos_benchmark_results.md` — Full benchmark report with system info, timing breakdown, precision comparison

### Timing Breakdown Categories
- **model_load_seconds**: Time to load 14B model weights from disk/HF cache to GPU
- **preprocess_seconds**: Input image encoding through Cosmos VAE + text encoding through T5
- **denoise_seconds**: DiT denoising loop (35 steps) — this is the main compute
- **postprocess_seconds**: Latent decoding through VAE + video encoding to MP4
- **total_e2e_seconds**: Wall-clock from image input to video file on disk

### Gotchas & Pitfalls
1. **Missing HF_TOKEN**: Model is gated — will fail with 401 if token not set or license not accepted at huggingface.co/nvidia/Cosmos-Predict2-14B-Video2World
2. **First-run model download**: ~50GB download on first run — takes 10-30 min depending on bandwidth. Cache with `-v hf_cache:/root/.cache/huggingface`
3. **No `-it` flags**: Running via SSH — interactive TTY will cause "input device is not a TTY" error
4. **JIT compilation on first inference**: Triton/ROCm JIT adds 2-5 minutes on first run. Do NOT kill the process early.
5. **SDPA fallback**: Without flash-attn for ROCm, attention uses `math` backend — expect 1.5-2x slower than flash attention
6. **Docker build before run**: The run.sh must build the image first — no pre-built image exists
7. **Memory fragmentation**: MUST set `PYTORCH_HIP_ALLOC_CONF=expandable_segments:True` or OOM on 14B model despite 192GB available
8. **`--shm-size=64g`**: Required for PyTorch DataLoader/multiprocessing. Default 64MB causes crashes.
9. **Video codec**: Use `imageio[ffmpeg]` — `cv2.VideoWriter` has codec issues in headless containers
10. **FP16 NaN risk**: Some Cosmos denoising steps may produce NaN in FP16 — the script must detect and report this rather than silently producing black frames
11. **diffusers Cosmos API**: Use `CosmosPredictPipeline.from_pretrained()` — NOT the deprecated `CosmosTextToWorldPipeline`
12. **ROCm device visibility**: If multiple GPUs, set `HIP_VISIBLE_DEVICES=0` to use only one MI300X
13. **Security context**: `--security-opt seccomp=unconfined` required for ROCm's HSA runtime to map GPU memory