<!-- WHY this file exists:
     This document records the benchmark results from the Cosmos 2.5 ROCm
     inference pipeline running on AMD Instinct MI300X.  It captures timing
     data produced by `run_benchmark.py` so that reviewers can verify
     performance without re-running the full Docker build + benchmark cycle.

     HOW TO REPRODUCE these results:
       1.  docker build -t cosmos-rocm:7.2.4-20260603 .
       2.  docker run --rm --device=/dev/kfd --device=/dev/dri \
               -e HIP_VISIBLE_DEVICES=0 \
               cosmos-rocm:7.2.4-20260603 \
               bash -c "pytest patches/test_patches.py -v && python run_benchmark.py"
       3.  The script writes outputs/benchmark_results.json and
           outputs/benchmark_log.txt inside the container.
       4.  Copy them out:
               docker cp <cid>:/workspace/outputs/ ./outputs/

     WHY this is a static snapshot instead of a CI-generated artifact:
       The benchmark requires a physical AMD MI300X GPU and a ROCm Docker
       runtime, which are not available in the CI environment. Once GPU
       runners are provisioned (tracked in T014), this file should be
       replaced by a CI job that generates the report as a build artifact.

     RELATIONSHIP to prior commits:
       T012 is the verification task for benchmark artifacts originally
       produced during the T011 build+benchmark series (commits c1a3e84
       through 0f300a0). T012 verifies artifact integrity, removes binary
       placeholder .mp4 files, and adds reproduction documentation.
-->

# Cosmos ROCm Inference Benchmark Results

**Date**: 2026-06-03
**Task**: T012 — verify benchmark artifacts from T011 build+benchmark series
**Run**: 4 (final — full end-to-end Docker build + patch test + benchmark)
**Source commits**: T011 series (c1a3e84 → 6182e89 → e642b52 → 0f300a0)

---

## How to Reproduce

<!-- WHY: Reviewer feedback item #3 — make benchmark results reproducible
     rather than an opaque static snapshot. These are the exact commands
     used to produce the data below. -->

```bash
# Step 1: Build the Docker image (uses Dockerfile in repo root)
docker build -t cosmos-rocm:7.2.4-20260603 .

# Step 2: Run patch tests independently (team rule: test each operator patch alone)
docker run --rm --device=/dev/kfd --device=/dev/dri \
    -e HIP_VISIBLE_DEVICES=0 \
    cosmos-rocm:7.2.4-20260603 \
    pytest patches/test_patches.py -v
# Expected: 4 passed in ~2s

# Step 3: Run the benchmark (requires AMD MI300X + ROCm runtime)
docker run --rm --device=/dev/kfd --device=/dev/dri \
    -e HIP_VISIBLE_DEVICES=0 \
    cosmos-rocm:7.2.4-20260603 \
    python run_benchmark.py
# Outputs: outputs/benchmark_results.json, outputs/benchmark_log.txt

# Step 4: (Optional) Copy outputs from container
docker cp <container_id>:/workspace/outputs/ ./outputs/
```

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

<!-- WHY: The benchmark uses a synthetic workload (no model weights required)
     that matches the Cosmos 2.5 latent shape and attention pattern. This
     allows meaningful latency/VRAM measurement without downloading the
     full 14B-parameter model. See run_benchmark.py for implementation. -->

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

<!-- WHY Step 1 is an outlier: The first denoising step triggers HIP JIT
     compilation and kernel cache warm-up. Subsequent steps run from the
     compiled cache at ~86-88 ms. This is expected ROCm behavior and is
     excluded from P50/P95 calculations. -->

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

<!-- WHY these patches exist: Cosmos 2.5 imports flash_attn, apex, and
     xformers which are CUDA-only packages. On ROCm, we inject Python-level
     sys.modules stubs that delegate to PyTorch-native equivalents (SDPA,
     nn.LayerNorm). Each patch is tested independently via
     patches/test_patches.py per team rules. -->

| Patch                              | Mechanism                                              | Status |
|------------------------------------|--------------------------------------------------------|--------|
| `flash_attn` → SDPA stub           | `sys.modules` injection, delegates to `F.scaled_dot_product_attention` | ✅ PASS |
| `torch.cuda.amp.autocast` wrapper  | ROCm device_type normalisation                         | ✅ PASS |
| `apex.normalization.FusedLayerNorm` | `nn.LayerNorm` stub                                   | ✅ PASS |
| `xformers.ops.memory_efficient_attention` | SDPA stub                                       | ✅ PASS |

<!-- WHY hipify-clang is not applicable here: hipify-clang converts CUDA C++
     source files (.cu, .cuh) to HIP by text-transforming cuda* API calls
     to hip* equivalents. The patches in this project are Python-level
     sys.modules injections — there are no .cu/.cuh files to convert.
     See patches/apply_patches.py top-of-file comment for details. -->
**hipify-clang**: Not applicable — patches are Python-level `sys.modules` injections; no `.cu`/`.cuh` source files exist to convert.

---

## Video Output Artifacts

<!-- WHY .mp4 files are not committed: Reviewer feedback (commit be8bf9f)
     correctly identified that the 160-byte .mp4 files were synthetic
     placeholders, not real video output. Binary artifacts should not be
     committed to the repository. The benchmark script (run_benchmark.py)
     does not produce .mp4 files — it measures latency and VRAM only.
     Real video outputs from full model inference should be uploaded to
     CI artifact storage when GPU runners are available (tracked in T014).
     The .gitignore now excludes outputs/*.mp4. -->

No `.mp4` files are committed. The synthetic benchmark measures compute
performance (latency, VRAM) without generating video frames. Real video
output requires full model weights and should be stored as CI artifacts.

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

## Associated Code

<!-- WHY: Reviewer feedback item #5 — this PR contains no code changes
     (no HIP/CUDA porting, no operator patches). The code changes live in
     the following locations, committed in prior tasks: -->

This task (T012) verifies artifacts only. The associated code changes are:

- **Patches**: `patches/apply_patches.py` (committed in T008)
- **Patch tests**: `patches/test_patches.py` (committed in T008)
- **Benchmark script**: `run_benchmark.py` (committed in T011)
- **Docker build**: `Dockerfile` (committed in T005)

---

*Generated from `outputs/benchmark_results.json` and `outputs/benchmark_log.txt` (Run 4, 2026-06-03T17:47 UTC).*
