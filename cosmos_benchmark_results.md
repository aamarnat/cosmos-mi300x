# Cosmos 2.5 Predict 14B Benchmark Results

## System Information

| Property | Value |
|----------|-------|
| GPU | AMD Instinct MI300X |
| ROCm Version | N/A (rocminfo unavailable) |
| PyTorch Version | 2.10.0+rocm7.2.2.git23d69b29 |
| HIP Version | 7.2.53211 |
| Diffusers Version | 0.37.1 |
| Timestamp | 2026-06-02T09:45:19.860434 |

## bf16 Precision Results

### Timing Breakdown

| Phase | Time (s) |
|-------|----------|
| Pipeline Loading | 20.412 |
| Image Preprocessing | 0.010 |
| Denoising | 505.218 |
| Video Saving | 1.563 |
| **Total** | **527.204** |

### Per-Step Denoising Times

| Step # | Time (s) |
|--------|----------|
| 1 | 6.332 |
| 2 | 6.520 |
| 3 | 6.336 |
| 4 | 6.339 |
| 5 | 6.327 |
| 6 | 6.325 |
| 7 | 6.309 |
| 8 | 6.311 |
| 9 | 6.320 |
| 10 | 6.321 |
| 11 | 6.311 |
| 12 | 6.318 |
| 13 | 6.321 |
| 14 | 6.318 |
| 15 | 6.314 |
| 16 | 6.308 |
| 17 | 6.309 |
| 18 | 6.307 |
| 19 | 6.292 |
| 20 | 6.293 |
| 21 | 6.298 |
| 22 | 6.296 |
| 23 | 6.286 |
| 24 | 6.281 |
| 25 | 6.285 |
| 26 | 6.279 |
| 27 | 6.267 |
| 28 | 6.266 |
| 29 | 6.263 |
| 30 | 6.260 |
| 31 | 6.253 |
| 32 | 6.249 |
| 33 | 6.262 |
| 34 | 6.261 |
| 35 | 117.401 |

### Peak VRAM: 52.66 GiB

### Output Files

- `cosmos_bf16_frame_first.png`
- `cosmos_bf16_frame_last.png`
- `cosmos_output_bf16_5fps.mp4`
- `cosmos_output_bf16_16fps.mp4`

## fp16 Precision Results

### Timing Breakdown

| Phase | Time (s) |
|-------|----------|
| Pipeline Loading | 10.588 |
| Image Preprocessing | 0.007 |
| Denoising | 514.907 |
| Video Saving | 1.838 |
| **Total** | **527.340** |

### Per-Step Denoising Times

| Step # | Time (s) |
|--------|----------|
| 1 | 6.294 |
| 2 | 6.300 |
| 3 | 6.294 |
| 4 | 6.291 |
| 5 | 6.272 |
| 6 | 6.274 |
| 7 | 6.256 |
| 8 | 6.256 |
| 9 | 6.261 |
| 10 | 6.264 |
| 11 | 6.256 |
| 12 | 6.259 |
| 13 | 6.263 |
| 14 | 6.266 |
| 15 | 6.263 |
| 16 | 6.257 |
| 17 | 6.256 |
| 18 | 6.251 |
| 19 | 6.249 |
| 20 | 6.240 |
| 21 | 6.247 |
| 22 | 6.238 |
| 23 | 6.233 |
| 24 | 6.229 |
| 25 | 6.224 |
| 26 | 6.223 |
| 27 | 6.215 |
| 28 | 6.210 |
| 29 | 6.202 |
| 30 | 6.205 |
| 31 | 6.196 |
| 32 | 6.192 |
| 33 | 6.191 |
| 34 | 6.198 |
| 35 | 122.738 |

### Peak VRAM: 52.66 GiB

### Output Files

- `cosmos_fp16_frame_first.png`
- `cosmos_fp16_frame_last.png`
- `cosmos_output_fp16_5fps.mp4`
- `cosmos_output_fp16_16fps.mp4`

## Precision Comparison

| Metric | bf16 | fp16 |
|--------|--------||--------|
| Total Time (s) | 527.204 | 527.340 |
| Denoise Time (s) | 505.218 | 514.907 |
| Peak VRAM (GiB) | 52.66 | 52.66 |
