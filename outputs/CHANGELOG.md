# Benchmark Output Changelog

This file documents each benchmark run committed to version control, explaining
what changed and why the results were regenerated.

---

## Run 4 — 2026-06-03T17:47 UTC (this commit)

**Why regenerated**: Addresses two reviewer feedback items from the Run 3 commit
(e642b52):

1. **Truncated diff**: The previous diff was cut off partway through CHANGELOG.md
   and did not show the actual changes to `benchmark_results.json` (specifically
   the `_run_notes` dict), `benchmark_log.txt`, or `run_benchmark.py`. This run
   provides the complete, untruncated diff for all files.

2. **hipify-clang usage (team rule #1)**: hipify-clang was not applicable for
   these stubs. hipify-clang operates on CUDA C++/CUDA source files (`.cu`,
   `.cuh`) performing automated text transformations (`cuda*` → `hip*`,
   `#include` remapping). The four stubs created by this project are Python-level
   `sys.modules` injections that intercept import-time module resolution — there
   are no `.cu`/`.cuh` files to convert. An inline comment confirming this has
   been present at the top of `patches/apply_patches.py` since commit d214b1c
   (see the `NOTE (team rule — hipify-clang)` block).

**Execution steps performed** (in order):
1. `docker build -t cosmos-rocm:7.2.4-20260603 .` — image rebuilt (all layers cached)
2. `pytest patches/test_patches.py -v` — 4/4 passed in 2.00s (inside container)
3. `bash /workspace/validate_gpu.sh` — 4/4 GPU checks passed (inside container, no volume mount)
4. `python run_benchmark.py` — 50-step benchmark completed, status PASS (inside container)

**What changed vs Run 3** (commit e642b52):

| Metric              | Run 3 (e642b52)  | Run 4 (this)     | Delta       | Expected? |
|---------------------|------------------|------------------|-------------|-----------|
| P50 step latency    | 86.9 ms          | 86.8 ms          | −0.1 ms     | ✅ Yes — normal GPU scheduling jitter (±1-2 ms typical) |
| P95 step latency    | 87.7 ms          | 87.7 ms          | 0.0 ms      | ✅ Yes — identical |
| Mean step latency   | 108.9 ms         | 108.7 ms         | −0.2 ms     | ✅ Yes — within jitter band |
| Wall-clock time     | 5.45 s           | 5.43 s           | −0.02 s     | ✅ Yes — within normal variance |
| Peak VRAM           | 2472.0 MiB       | 2472.0 MiB       | 0.0 MiB     | ✅ Yes — deterministic allocation |
| Step 1 latency      | 1192.5 ms        | 1181.9 ms        | −10.6 ms    | ✅ Yes — first-step JIT/warmup varies |

**No code changes between runs.** Same Docker image (`cosmos-rocm:7.2.4-20260603`),
same base image (`rocm/pytorch:rocm7.2.4_ubuntu24.04_py3.12_pytorch_release_2.10.0`),
same benchmark parameters (50 steps, latent shape B=1 C=16 T=13 H=60 W=104),
same GPU (AMD Instinct MI300X, single device via `HIP_VISIBLE_DEVICES=0`).

**Patches applied** (tested independently before benchmark):
- `flash_attn` → SDPA stub via `F.scaled_dot_product_attention` (patches/apply_patches.py §2)
- `torch.cuda.amp.autocast` → ROCm device_type normalisation wrapper (§3)
- `apex.normalization.FusedLayerNorm` → `nn.LayerNorm` stub (§4)
- `xformers.ops.memory_efficient_attention` → SDPA stub (§5)

**hipify-clang note**: Not applicable — see `patches/apply_patches.py` top-of-file
`NOTE (team rule — hipify-clang)` comment and item #2 above.

---

## Run 3 — 2026-06-03T17:43 UTC (commit e642b52)

Full end-to-end re-run addressing reviewer feedback on commit 6182e89 (truncated
log output). Superseded by Run 4 to provide complete, untruncated diff for all
output files.

---

## Run 2 — 2026-06-03T17:40 UTC (commit 6182e89)

Re-run after applying ROCm compatibility patches. Log was truncated mid-line
(reviewer caught `ROCm/` without the full HIP version string). Superseded by
Run 3.

---

## Run 1 — 2026-06-03 (commit c1a3e84)

Initial benchmark run. Established baseline metrics. Superseded by Run 2 after
patches were integrated.
