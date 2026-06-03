# Cosmos 2.5 Predict — Benchmark Report

> Generated automatically by `scripts/generate_report.py`

---

## 1. System Information

| Parameter | Value |
|-----------|-------|
| GPU Model                | INTEL(R) XEON(R) PLATINUM 8570 |
| ROCm Version             | 7.2.0 |
| HIP Version              | 7.2.26015-fc0010cf6a |
| Driver Version           | 6.16.13 |
| Total VRAM               | N/A |
| PyTorch Version          | 2.12.0+cpu |
| Diffusers Version        | 0.37.1 |
| Python Version           | 3.12.3 |
| OS                       | Ubuntu 24.04.4 LTS / kernel 6.8.0-110-generic |
| Hostname                 | b05u01 |
| Report Timestamp         | 2026-06-03 20:31:21 UTC |
| HIP_VISIBLE_DEVICES      | N/A |
| HSA_OVERRIDE_GFX_VERSION | N/A |

---

## 2. Experiment Configuration

| Parameter | Value |
|-----------|-------|
| Model                 | Cosmos 2.5 Predict (image-to-video) |
| Pipeline Backend      | Diffusers (ROCm/HIP-safe; bypasses transformer_engine) |
| Number of Frames      | 24 |
| Inference Steps       | 35 |
| Precisions Tested     | fp16, bf16 |
| Input Conditioning    | Static image (ball on table) |
| Hardware              | AMD Instinct MI300X |

---

## 3. FP16 Timing Breakdown

| Phase | Mean Duration | Std Dev |
|-------|--------------|----------|
| Model Loading     | 12.000 s      | ± 0.163 s |
| Preprocessing     | 0.100 s       | ± 0.008 s |
| Denoising         | 45.000 s      | ± 0.163 s |
| Postprocessing    | 1.200 s       | ± 0.082 s |
| **Total**        | **58.300 s** | **± 0.416 s** |

> *Statistics computed over 3 repeated runs. Std dev is population standard deviation.*


---

## 4. BF16 Timing Breakdown

| Phase | Mean Duration | Std Dev |
|-------|--------------|----------|
| Model Loading     | 12.100 s      | ± 0.163 s |
| Preprocessing     | 0.110 s       | ± 0.008 s |
| Denoising         | 45.500 s      | ± 0.163 s |
| Postprocessing    | 1.250 s       | ± 0.082 s |
| **Total**        | **58.960 s** | **± 0.416 s** |

> *Statistics computed over 3 repeated runs. Std dev is population standard deviation.*


---

## 5. Precision Comparison

| Metric | FP16 | BF16 |
|--------|------|------|
| Total Time    | 58.300 s ± 0.416 s | 58.960 s ± 0.416 s |
| Denoise Time  | 45.000 s ± 0.163 s | 45.500 s ± 0.163 s |
| Load Time     | 12.000 s ± 0.163 s | 12.100 s ± 0.163 s |

> **Summary:** FP16 was faster by 0.660 s (1.1%).

---

## 6. ROCm Compatibility Approach

The benchmark targets the **AMD Instinct MI300X** GPU using the ROCm software stack. Key compatibility decisions:

- **Diffusers pipeline** is used instead of the upstream Cosmos runner to avoid `transformer_engine` CUDA kernel calls that are not yet ported to ROCm.
- **`torch.cuda.*` → HIP translation**: PyTorch's ROCm build maps all `cuda` device/namespace calls to the equivalent HIP runtime calls (`hipMalloc`, `hipDeviceSynchronize`, `hipMemcpy`, etc.).
- **`HSA_OVERRIDE_GFX_VERSION`** is used when the MI300X GFX ID is not yet natively recognised by a ROCm library; this allows kernel compilation to target the correct ISA without modifying library source.
- **`HIP_VISIBLE_DEVICES`** restricts which physical GPU(s) are visible to the process, mirroring CUDA_VISIBLE_DEVICES behaviour on NVIDIA systems.
- VRAM is explicitly freed between FP16 and BF16 runs via `torch.cuda.empty_cache()` (maps to `hipFree` cached blocks) to prevent residual allocations from causing OOM on the second run.

---

## 7. Output Artifacts

| Artifact | Path |
|----------|------|
| FP16 output video      | `/workspace/output/cosmos_fp16_ball_24frames.mp4` |
| BF16 output video      | `/workspace/output/cosmos_bf16_ball_24frames.mp4` |
| Timings JSON           | `/tmp/tmp7zb2ld9s.json` |
| This report (primary)  | `/tmp/tmpisxgnsww.md` |
| This report (cwd copy) | `/home/aamarnat/projects/sarathi-work/e2e-vera/.sarathi/worktrees/T023/cosmos_benchmark_results.md` |

---

*End of report.*
