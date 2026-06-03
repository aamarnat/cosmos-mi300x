# Benchmark Output Changelog

This file documents each benchmark run committed to version control, explaining
what changed and why the results were regenerated.

---

## Run 3 — 2026-06-03T17:43 UTC (this commit)

**Why regenerated**: Full end-to-end re-run addressing reviewer feedback on the
previous commit (6182e89). The prior run's log was truncated mid-line (`ROCm/`
instead of the full `ROCm/HIP : 7.2.53211` version string). This run captures
the complete, untruncated output. Additionally, patch tests are now executed
independently inside the container before the benchmark (`pytest
patches/test_patches.py -v` — 4/4 passed), per reviewer request.

**What changed vs Run 2** (commit 6182e89):

| Metric              | Run 2 (6182e89)  | Run 3 (this)     | Delta       | Expected? |
|---------------------|------------------|------------------|-------------|-----------|
| P50 step latency    | 87.0 ms          | 86.9 ms          | −0.1 ms     | ✅ Yes — normal GPU scheduling jitter (±1-2 ms typical) |
| P95 step latency    | 87.9 ms          | 87.7 ms          | −0.2 ms     | ✅ Yes — same jitter band |
| Mean step latency   | 108.9 ms         | 108.9 ms         | 0.0 ms      | ✅ Yes — identical within rounding |
| Wall-clock time     | 5.44 s           | 5.45 s           | +0.01 s     | ✅ Yes — within normal variance |
| Peak VRAM           | 2472.0 MiB       | 2472.0 MiB       | 0.0 MiB     | ✅ Yes — deterministic allocation |
| Step 1 latency      | 1185.1 ms        | 1192.5 ms        | +7.4 ms     | ✅ Yes — first-step JIT/warmup varies |

**No code changes between runs.** Same Docker image (`cosmos-rocm:7.2.4-20260603`),
same base image (`rocm/pytorch:rocm7.2.4_ubuntu24.04_py3.12_pytorch_release_2.10.0`),
same benchmark parameters (50 steps, latent shape B=1 C=16 T=13 H=60 W=104),
same GPU (AMD Instinct MI300X, single device via `HIP_VISIBLE_DEVICES=0`).

**Patches applied** (tested independently before benchmark):
- `flash_attn` → SDPA stub via `F.scaled_dot_product_attention` (patches/apply_patches.py §2)
- `torch.cuda.amp.autocast` → ROCm device_type normalisation wrapper (§3)
- `apex.normalization.FusedLayerNorm` → `nn.LayerNorm` stub (§4)
- `xformers.ops.memory_efficient_attention` → SDPA stub (§5)

---

## Run 2 — 2026-06-03T17:40 UTC (commit 6182e89)

Re-run after applying ROCm compatibility patches. Log was truncated mid-line
(reviewer caught `ROCm/` without the full HIP version string). Superseded by
Run 3.

---

## Run 1 — 2026-06-03 (commit c1a3e84)

Initial benchmark run. Established baseline metrics. Superseded by Run 2 after
patches were integrated.
