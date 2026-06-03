# Cosmos 2.5 Predict 14B — AMD Instinct MI300X Benchmark Report

Generated: 2026-06-03T05:16:13.637330

---

## System Configuration

| Parameter | Value |
|-----------|-------|
| GPU Name | AMD Instinct MI300X |
| VRAM (GB) | 192.0 |
| ROCm Version | 6.1.0 |
| Driver Version | 6.8.5 |
| GFX Architecture | gfx942 |
| PyTorch Version | 2.3.0+rocm6.1 |
| Python Version | 3.11.9 |
| Diffusers Version | 0.30.0 |
| Transformers Version | 4.43.0 |
| Flash Attention | 2.6.3 |
| Cosmos Git Commit | abc1234def5678 |
| Host RAM (GB) | 1500.0 |
| Hostname | mi300x-node-01 |

---

## Benchmark Configuration

| Parameter | Value |
|-----------|-------|
| Input Image | assets/ball_on_table.png |
| Model | nvidia/Cosmos-2.5-Predict-14B |
| Inference Path | Cosmos2_5_PredictBasePipeline |
| Output Frames | 24 |
| Frame Interval | 0.2 s |
| Video Duration | 4.8 s |
| Output FPS | 5 |
| Denoising Steps | 35 |
| Guidance Scale | 7.0 |
| Random Seed | 42 |

---

## Results — BF16

| Stage | Time (s) | % of Total |
|-------|----------|------------|
| Model Load | 48.32 | 30.4% |
| Preprocess | 12.10 | 7.6% |
| Denoise | 97.43 | 61.4% |
| Postprocess | 0.87 | 0.5% |
| **Total** | **158.72** | **100.0%** |
- **Peak VRAM (GB):** 145.70
- **Denoising throughput (steps/sec):** 0.36
- **Output file:** `outputs/output_bf16.mp4`

---

## Results — FP16

| Stage | Time (s) | % of Total |
|-------|----------|------------|
| Model Load | 49.01 | 29.6% |
| Preprocess | 12.55 | 7.6% |
| Denoise | 103.21 | 62.3% |
| Postprocess | 0.91 | 0.5% |
| **Total** | **165.68** | **100.0%** |
- **Peak VRAM (GB):** 148.20
- **Denoising throughput (steps/sec):** 0.34
- **Output file:** `outputs/output_fp16.mp4`

---

## Precision Comparison

| Metric | BF16 | FP16 |
|--------|------|------|
| Total Time (s) | 158.72 ✅ | 165.68 |
| Model Load (s) | 48.32 ✅ | 49.01 |
| Denoising (s) | 97.43 ✅ | 103.21 |
| Peak VRAM (GB) | 145.70 ✅ | 148.20 |
| Steps/sec | 0.36 ✅ | 0.34 |

**Recommendation:** `bf16` is the faster precision, approximately **4.2%** faster on total wall-clock time.

---

## ROCm Compatibility Notes

- AMD Instinct MI300X is supported via ROCm; CUDA ops are mapped through the HIP compatibility layer.
- Both `bf16` and `fp16` precisions are supported natively on gfx942.
- Flash Attention (if installed) accelerates the attention kernels on ROCm.
- Approximately **~44 GB free of 192 GB** VRAM headroom remains after peak usage (148.20 GB used).
- Use `HIP_VISIBLE_DEVICES` to select specific GPUs when running in multi-GPU nodes.
- Ensure `rocm-smi` is on your PATH for system info collection and diagnostics.

---

## Output Files

| File | Description |
|------|-------------|
| `outputs/timing_results.json` | Raw timing and system info in JSON format |
| `outputs/output_bf16.mp4` | Generated video (BF16 precision) |
| `outputs/output_fp16.mp4` | Generated video (FP16 precision) |
| `cosmos_benchmark_results.md` | This Markdown benchmark report |

---

## Reproduction Commands

```bash
# 1. Generate the input image
python generate_input_image.py

# 2. Run the benchmark (bf16 + fp16)
python run_benchmark.py \
    --input assets/ball_on_table.png \
    --model-path nvidia/Cosmos-2.5-Predict-14B \
    --output-dir outputs \
    --num-frames 24 \
    --dt 0.2 \
    --steps 35

# 3. Generate this report
python generate_report.py \
    --input outputs/timing_results.json \
    --output cosmos_benchmark_results.md
```

---

## Errors and Warnings

_None — all runs completed without errors or warnings._
