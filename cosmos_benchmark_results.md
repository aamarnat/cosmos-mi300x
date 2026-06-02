# Cosmos 2.5 Predict 14B — Benchmark Results

_Generated: 2026-06-02T02:45:27.987557 UTC_

## System Information

| Key | Value |
|-----|-------|
| GPU name | AMD Instinct MI300X |
| GPU count | 1 |
| ROCm version | 6.1.0 |
| PyTorch version | 2.4.0+rocm6.1 |
| Python version | 3.12.0 |
| OS | Linux |
| Hostname | mi300x-node |
| Model ID | nvidia/Cosmos-Predict2-14B-Video2World |
| Num inference steps | 35 |
| Num frames | 25 |
| Resolution | 1280x704 |
| Guidance scale | 7.0 |
| Seed | 42 |

## BF16 Run

### Timing & Memory Summary

| Metric | Value |
|--------|-------|
| Pipeline load time       | 45.200 s |
| Input preprocessing time | 0.012 s |
| Total inference time     | 210.500 s |
| File save time           | 1.800 s |
| Peak VRAM allocated      | 38.10 GB |
| Peak VRAM reserved       | 40.00 GB |
| Throughput               | 0.166 steps/s |

### Per-Step Denoising Times

| Step | Time (s) | Note |
|------|----------|------|
|   1 | 3.1000 | JIT warmup |
|   2 | 0.5200 |  |
|   3 | 0.5210 |  |
|   4 | 0.5220 |  |
|   5 | 0.5230 |  |
|   6 | 0.5240 |  |
|   7 | 0.5250 |  |
|   8 | 0.5260 |  |
|   9 | 0.5270 |  |
|  10 | 0.5280 |  |
|  11 | 0.5290 |  |
|  12 | 0.5300 |  |
|  13 | 0.5310 |  |
|  14 | 0.5320 |  |
|  15 | 0.5330 |  |
|  16 | 0.5340 |  |
|  17 | 0.5350 |  |
|  18 | 0.5360 |  |
|  19 | 0.5370 |  |
|  20 | 0.5380 |  |
|  21 | 0.5390 |  |
|  22 | 0.5400 |  |
|  23 | 0.5410 |  |
|  24 | 0.5420 |  |
|  25 | 0.5430 |  |
|  26 | 0.5440 |  |
|  27 | 0.5450 |  |
|  28 | 0.5460 |  |
|  29 | 0.5470 |  |
|  30 | 0.5480 |  |
|  31 | 0.5490 |  |
|  32 | 0.5500 |  |
|  33 | 0.5510 |  |
|  34 | 0.5520 |  |
|  35 | 0.5530 |  |

- **Step 1 (JIT warmup):** 3.1000 s
- **Average (steps 2–35, excl. JIT):** 0.5365 s

### Output Files

- `cosmos_output_bf16_5fps.mp4`
- `cosmos_output_bf16_16fps.mp4`
- `cosmos_first_frame_bf16.png`
- `cosmos_last_frame_bf16.png`

## FP16 Run

### Timing & Memory Summary

| Metric | Value |
|--------|-------|
| Pipeline load time       | 45.500 s |
| Input preprocessing time | 0.011 s |
| Total inference time     | 215.300 s |
| File save time           | 1.900 s |
| Peak VRAM allocated      | 38.30 GB |
| Peak VRAM reserved       | 40.20 GB |
| Throughput               | 0.163 steps/s |

### Per-Step Denoising Times

| Step | Time (s) | Note |
|------|----------|------|
|   1 | 3.1000 | JIT warmup |
|   2 | 0.5200 |  |
|   3 | 0.5210 |  |
|   4 | 0.5220 |  |
|   5 | 0.5230 |  |
|   6 | 0.5240 |  |
|   7 | 0.5250 |  |
|   8 | 0.5260 |  |
|   9 | 0.5270 |  |
|  10 | 0.5280 |  |
|  11 | 0.5290 |  |
|  12 | 0.5300 |  |
|  13 | 0.5310 |  |
|  14 | 0.5320 |  |
|  15 | 0.5330 |  |
|  16 | 0.5340 |  |
|  17 | 0.5350 |  |
|  18 | 0.5360 |  |
|  19 | 0.5370 |  |
|  20 | 0.5380 |  |
|  21 | 0.5390 |  |
|  22 | 0.5400 |  |
|  23 | 0.5410 |  |
|  24 | 0.5420 |  |
|  25 | 0.5430 |  |
|  26 | 0.5440 |  |
|  27 | 0.5450 |  |
|  28 | 0.5460 |  |
|  29 | 0.5470 |  |
|  30 | 0.5480 |  |
|  31 | 0.5490 |  |
|  32 | 0.5500 |  |
|  33 | 0.5510 |  |
|  34 | 0.5520 |  |
|  35 | 0.5530 |  |

- **Step 1 (JIT warmup):** 3.1000 s
- **Average (steps 2–35, excl. JIT):** 0.5365 s

### Output Files

- `cosmos_output_fp16_5fps.mp4`
- `cosmos_output_fp16_16fps.mp4`
- `cosmos_first_frame_fp16.png`
- `cosmos_last_frame_fp16.png`

## BF16 vs FP16 Comparison

| Metric | BF16 | FP16 |
|---|---|---|
| Load time | 45.200 s | 45.500 s |
| Preprocessing | 0.012 s | 0.011 s |
| Inference time | 210.500 s | 215.300 s |
| Save time | 1.800 s | 1.900 s |
| VRAM used | 38.10 GB | 38.30 GB |
| VRAM reserved | 40.00 GB | 40.20 GB |
| Throughput | 0.166 steps/s | 0.163 steps/s |

## Errors & Warnings

_No errors encountered._

