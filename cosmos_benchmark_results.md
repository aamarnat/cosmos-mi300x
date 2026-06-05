# Cosmos 2.5 Predict 14B — MI300X Benchmark Results

## System Information

| Field | Value |
|---|---|
| GPU | Test GPU |
| GPU Memory | 192 GB |
| ROCm Version | 6.2.3 |
| PyTorch Version | 2.3.0 |
| Driver Version | test |

## Timing Results

### FP16

| Phase | Wall Time (s) | GPU Time (ms) |
|---|---|---|
| Model Loading | 10.00 | 9800.00 |
| Preprocessing | 1.50 | 1400.00 |
| Denoising | 30.00 | 29500.00 |
| Postprocessing | 2.00 | 1900.00 |
| **Total** | 43.50 | 42600.00 |

### BF16

| Phase | Wall Time (s) | GPU Time (ms) |
|---|---|---|
| Model Loading | 11.00 | 10800.00 |
| Preprocessing | 1.80 | 1700.00 |
| Denoising | 35.00 | 34200.00 |
| Postprocessing | 2.50 | 2400.00 |
| **Total** | 50.30 | 49100.00 |

## Comparison

| Metric | FP16 | BF16 | Winner |
|---|---|---|---|
| Total Wall Time (s) | 43.50 | 50.30 | FP16 |
| Denoising Wall Time (s) | 30.00 | 35.00 | FP16 |

## Recommendation

FP16 is faster overall by 13.5%.

## Output Videos

- `cosmos_output_fp16.mp4`
- `cosmos_output_bf16.mp4`

## Notes

- Transformer Engine replaced with pure PyTorch
- Flash Attention adaptation
- ROCm compatibility shim
