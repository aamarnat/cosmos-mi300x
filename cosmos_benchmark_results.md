# Cosmos ROCm Inference Benchmark Results

**Date**: 2026-06-03  
**Run**: 4 (final — full end-to-end Docker build + patch test + benchmark)  
**Commit context**: T011 series (c1a3e84 → e642b52 → 6182e89 → 0f300a0)

---

## Environment

| Field            | Value                                                                 |
|------------------|-----------------------------------------------------------------------|
| Python           | 3.12.3                                                                |
| PyTorch          | 2.10.0+rocm7.2.4.git3d3aa833                                          |
| ROCm / HIP       | 7.2.53211                                                             |
| GPU              | AMD Instinct MI300X                                                   |
| Total VRAM       | 192.0 GiB                                                             |
| Docker image     | cosmos-rocm:7.2.4-20260603                                            |
| Base image       | rocm/pytorch:rocm7.2.4_ubuntu24.04_py3.12_pytorch_release_2.10.0     |
| Device           | cuda:0 (HIP_VISIBLE_DEVICES=0, single GPU)                            |
| dtype            | torch.float16                                                         |

---

## Benchmark Configuration

| Parameter         | Value                                      |
|-------------------|--------------------------------------------|
| Model             | Cosmos 2.5 video diffusion (synthetic run) |
| Benchmark ID      | cosmos-rocm-synthetic                      |
| Latent shape      | B=1, C=16, T=13, H=60, W=104              |
| Sequence length   | 81,120 (T × H × W)                        |
| Denoising steps   | 50                                         |
| Warm-up steps     | 3 (excluded from timing)                   |

---

## Timing Results

| Metric                  | Value        |
|-------------------------|--------------|
| Total wall-clock time   | **5.434 s**  |
| Mean step latency       | **108.678 ms** |
| P50 step latency        | **86.788 ms** |
| P95 step latency        | **87.732 ms** |
| Step 1 latency (JIT)    | 1181.921 ms  |
| Steady-state range      | 85.2 – 87.9 ms |

---

## Memory Results

| Metric       | Value        |
|--------------|--------------|
| Peak VRAM    | **2472.0 MiB** |

---

## Status

**PASS** — all 50 steps completed successfully, all 4/4 GPU validation checks passed, all 4/4 patch tests passed.

---

## Per-Step Latency (ms)

| Step | Latency (ms) | Step | Latency (ms) | Step | Latency (ms) | Step | Latency (ms) | Step | Latency (ms) |
|------|--------------|------|--------------|------|--------------|------|--------------|------|--------------|
|  1   | 1181.921     | 11   | 86.006       | 21   | 87.732       | 31   | 87.343       | 41   | 87.297       |
|  2   | 86.788       | 12   | 86.401       | 22   | 87.223       | 32   | 86.478       | 42   | 86.440       |
|  3   | 85.787       | 13   | 86.429       | 23   | 86.625       | 33   | 86.756       | 43   | 87.316       |
|  4   | 86.069       | 14   | 86.865       | 24   | 87.648       | 34   | 87.441       | 44   | 87.669       |
|  5   | 86.224       | 15   | 85.244       | 25   | 87.076       | 35   | 87.083       | 45   | 87.256       |
|  6   | 86.112       | 16   | 86.327       | 26   | 86.605       | 36   | 86.440       | 46   | 86.637       |
|  7   | 85.336       | 17   | 87.035       | 27   | 86.996       | 37   | 86.114       | 47   | 87.901       |
|  8   | 86.676       | 18   | 86.220       | 28   | 86.372       | 38   | 86.659       | 48   | 87.035       |
|  9   | 87.176       | 19   | 87.136       | 29   | 86.534       | 39   | 86.615       | 49   | 87.554       |
| 10   | 86.827       | 20   | 86.693       | 30   | 87.406       | 40   | 87.230       | 50   | 87.125       |

*Step 1 includes first-step JIT compilation overhead; excluded from P50/P95 calculations.*

---

## Patches Applied

| Patch                              | Mechanism                                              | Status |
|------------------------------------|--------------------------------------------------------|--------|
| `flash_attn` → SDPA stub           | `sys.modules` injection, delegates to `F.scaled_dot_product_attention` | ✅ PASS |
| `torch.cuda.amp.autocast` wrapper  | ROCm device_type normalisation                         | ✅ PASS |
| `apex.normalization.FusedLayerNorm` | `nn.LayerNorm` stub                                   | ✅ PASS |
| `xformers.ops.memory_efficient_attention` | SDPA stub                                       | ✅ PASS |

**hipify-clang**: Not applicable — patches are Python-level `sys.modules` injections; no `.cu`/`.cuh` source files exist to convert.

---

## Run Log (excerpt)

```
[17:47:39] ============================================================
[17:47:39] Cosmos ROCm Inference Benchmark
[17:47:39] ============================================================
[17:47:39] Python   : 3.12.3
[17:47:39] PyTorch  : 2.10.0+rocm7.2.4.git3d3aa833
[17:47:39] ROCm/HIP : 7.2.53211
[17:47:39] CUDA avail: True
[17:47:39] GPU count : 1
[17:47:39] Device: cuda:0  |  Dtype: torch.float16
[17:47:39] Latent shape: (B=1, C=16, T=13, H=60, W=104)
[17:47:39] Sequence length (T×H×W): 81,120
[17:47:39] Denoising steps: 50
[17:47:39] GPU: AMD Instinct MI300X  |  Total VRAM: 192.0 GiB
[17:47:39] Tensor allocation: 269.6 ms
[17:47:40] Warm-up complete.
[17:47:41]   step   1/50  latency=1181.9 ms
[17:47:42]   step  11/50  latency=86.0 ms
[17:47:43]   step  21/50  latency=87.7 ms
[17:47:44]   step  31/50  latency=87.3 ms
[17:47:45]   step  41/50  latency=87.3 ms
[17:47:46]   step  50/50  latency=87.1 ms
[17:47:46] Total wall-clock time : 5.43 s
[17:47:46] Mean step latency     : 108.7 ms
[17:47:46] P50 step latency      : 86.8 ms
[17:47:46] P95 step latency      : 87.7 ms
[17:47:46] Peak VRAM             : 2472.0 MiB
```

---

*Generated from `outputs/benchmark_results.json` and `outputs/benchmark_log.txt` (Run 4, 2026-06-03T17:47 UTC).*
