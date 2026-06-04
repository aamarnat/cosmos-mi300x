# Cosmos 2.5 Predict 14B — MI300X Benchmark Results


---

> **Generated**: 2026-06-04  
> **Report script**: `python scripts/generate_report.py`  
> **Source repo**: `e2e-vera` / branch `T035`


---

## System Information

| Property | Value |
| --- | --- |
| GPU Name | N/A |
| VRAM (total) | N/A |
| GPU Count | 0 |
| ROCm Version | 7.2.0 |
| HIP Version | N/A |
| Driver Version | 6.16.13 |
| PyTorch Version | 2.12.0+cpu |
| Python Version | 3.12.3 |
| OS | Linux-6.8.0-110-generic-x86_64-with-glibc2.39 |
| Kernel | 6.8.0-110-generic |
| CPU Model | INTEL(R) XEON(R) PLATINUM 8570 |
| System RAM | 2015.4 GiB |

---

## Experiment Configuration

- **Model ID**: `nvidia/Cosmos-Predict2.5-14B`
- **Parameters**: 14.4B
- **Precision modes tested**: bf16, fp16
- **Attention implementation**: sdpa (torch SDPA → AMD CK kernels)
- **Input image**: `inputs/ball_on_table.png` (resized to 1280×704)
- **Output resolution**: 1280×704
- **Denoising steps**: 35 (default)
- **Frames generated**: 24 (default)
- **Denoising runs**: 3 (for mean ± stddev reporting)

---

## Timing Results — BF16
**Reproduce**: `python scripts/run_benchmark.py --precision bf16`

> ⚠️ **Not run** — `outputs/timing_bf16.json` was not found.

---

## Timing Results — FP16
**Reproduce**: `python scripts/run_benchmark.py --precision fp16`

> ⚠️ **Not run** — `outputs/timing_fp16.json` was not found.

---

## Precision Comparison
> ⚠️ Neither BF16 nor FP16 timing data is available — comparison skipped.

---

## Output Video Information

| Property | BF16 | FP16 |
| --- | --- | --- |
| File path | `not found` | `not found` |
| Size (bytes) | N/A | N/A |
| Size (human) | N/A | N/A |
| Duration (s) | N/A | N/A |
| Frames | N/A | N/A |
| FPS | N/A | N/A |

---

## ROCm Compatibility Notes

Three patches are applied at import time via `cosmos_rocm_patches/` to make Cosmos-Predict2.5-14B run on MI300X without modifying upstream model code:

1. **`transformer_engine` replaced with pure-PyTorch shim** (`te_shim.py`) — the upstream code imports `transformer_engine` for fused attention and linear layers, which is NVIDIA-only. The shim intercepts those imports and re-routes them to standard `torch.nn` equivalents so no CUDA-specific extension is loaded.

2. **`flash-attn` bypassed, `torch SDPA` used** (routes to AMD CK kernels) — `flash_attn` is compiled for CUDA and will not load under ROCm. The patch monkeypatches the attention call-sites to use `torch.nn.functional.scaled_dot_product_attention` instead, which dispatches to AMD Composable Kernel (CK) fused attention kernels on gfx942 hardware.

3. **`get_device_cc()` patched for ROCm** (returns `(9, 4)` for `gfx942`) — some code paths gate on CUDA compute-capability tuples returned by `torch.cuda.get_device_capability()`. Under ROCm this returns a HIP architecture string instead of an integer pair. The patch wraps the function to return `(9, 4)` when the current device is `gfx942` (MI300X), preserving compatibility with capability checks.

---

## Reproduction Instructions

### 1. Build the Docker image

```bash
docker build -t cosmos-mi300x .
```

### 2. Run the container

```bash
docker run --rm \
  --device=/dev/kfd \
  --device=/dev/dri \
  --group-add video \
  --cap-add=SYS_PTRACE \
  --security-opt seccomp=unconfined \
  --shm-size 16G \
  -v $(pwd)/outputs:/workspace/outputs \
  -v $(pwd)/inputs:/workspace/inputs \
  cosmos-mi300x \
  bash scripts/run_both_precisions.sh
```

### 3. Run BF16 only

```bash
docker run --rm \
  --device=/dev/kfd \
  --device=/dev/dri \
  --group-add video \
  --cap-add=SYS_PTRACE \
  --security-opt seccomp=unconfined \
  --shm-size 16G \
  -v $(pwd)/outputs:/workspace/outputs \
  -v $(pwd)/inputs:/workspace/inputs \
  cosmos-mi300x \
  python scripts/run_benchmark.py --precision bf16
```

### 4. Generate this report

```bash
python scripts/generate_report.py
```

> **Required Docker flags** (all six are mandatory):
> - `--device=/dev/kfd` — exposes the KFD (Kernel Fusion Driver) for GPU compute
> - `--device=/dev/dri` — exposes DRM render nodes for GPU memory access
> - `--group-add video` — grants the container's user access to the `video` group
> - `--cap-add=SYS_PTRACE` — required by ROCm profiling tools
> - `--security-opt seccomp=unconfined` — allows ROCm system calls blocked by the default seccomp profile
> - `--shm-size 16G` — increases shared memory; PyTorch DataLoader workers use `/dev/shm`

---

## Raw Timing Data (JSON)

### BF16

> Not available — `outputs/timing_bf16.json` was not found.

### FP16

> Not available — `outputs/timing_fp16.json` was not found.

---

## Anomalies & Notes

1. ⚠️ **BF16 timing data missing** — `outputs/timing_bf16.json` was not found. Run `python scripts/run_benchmark.py --precision bf16` to generate it.

2. ⚠️ **FP16 timing data missing** — `outputs/timing_fp16.json` was not found. Run `python scripts/run_benchmark.py --precision fp16` to generate it.

3. ℹ️ **FP16 precision warning** — FP16 (float16) may produce numerical differences, NaN values, or quality degradation compared to BF16 on MI300X (gfx942). BF16 has a wider exponent range (8 bits vs 5 bits), making it significantly more numerically stable for large transformer models. Prefer BF16 for production use.

4. ⚠️ **System anomaly**: GPU not detected (count=0, name=N/A). The cosmos section references 'sdpa (torch SDPA → AMD CK kernels)' which implies GPU/ROCm execution, but no GPU is visible to PyTorch in this environment. This is expected when collecting system info outside the ROCm Docker container.

5. ⚠️ **System anomaly**: PyTorch is a CPU-only build (2.12.0+cpu) but the target workload is a 14.4B-parameter GPU model (nvidia/Cosmos-Predict2.5-14B). Inference will fail or fall back to CPU, which is impractical for a model of this size.

6. ⚠️ **System anomaly**: Critical package 'transformers' is not installed. The Cosmos inference pipeline requires it.

7. ⚠️ **System anomaly**: Critical package 'accelerate' is not installed. The Cosmos inference pipeline requires it.

8. ℹ️ **GPU count is 0 in system_info.json** — this is expected when `collect_system_info.py` runs outside the ROCm Docker container. Inside the container with `--device=/dev/kfd` `--device=/dev/dri`, the MI300X GPUs will be visible.

