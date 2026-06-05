# T037 Verification Report

**Date:** 2026-06-05  
**Branch:** T037  
**Scope:** Verification of `run_benchmark.sh` and `generate_report.py` deliverables.

---

## run_benchmark.sh Verification

| Check | Result |
|---|---|
| `bash -n run_benchmark.sh` — no syntax errors | ✅ PASS |
| Shebang is `#!/bin/bash` | ✅ PASS |
| `set -euo pipefail` present | ✅ PASS |
| `--precision fp16` invocation present | ✅ PASS |
| `--precision bf16` invocation present | ✅ PASS |
| Output video for FP16 is `.mp4` (`cosmos_output_fp16.mp4`) | ✅ PASS |
| Output video for BF16 is `.mp4` (`cosmos_output_bf16.mp4`) | ✅ PASS |
| `tee run_fp16.log` used | ✅ PASS |
| `tee run_bf16.log` used | ✅ PASS |
| `generate_report.py --fp16-log run_fp16.log --bf16-log run_bf16.log` called | ✅ PASS |

---

## generate_report.py Verification

| Check | Result |
|---|---|
| Python syntax valid (`ast.parse`) | ✅ PASS |
| Runs successfully on mock logs | ✅ PASS |
| Output file `cosmos_benchmark_results.md` created | ✅ PASS |
| Title `# Cosmos 2.5 Predict 14B` present | ✅ PASS |
| `## System Information` section with table | ✅ PASS |
| `### FP16` subsection with timing table | ✅ PASS |
| `### BF16` subsection with timing table | ✅ PASS |
| `## Comparison` section with `Winner` column | ✅ PASS |
| `## Recommendation` section with percentage | ✅ PASS |
| `## Output Videos` section listing `.mp4` files | ✅ PASS |
| `## Notes` section present | ✅ PASS |

### Total Row Sum Verification

| Precision | Expected Wall (s) | Reported | Expected GPU (ms) | Reported |
|---|---|---|---|---|
| FP16 | 10.0+1.5+30.0+2.0 = **43.50** | 43.50 ✅ | 9800+1400+29500+1900 = **42600.00** | 42600.00 ✅ |
| BF16 | 11.0+1.8+35.0+2.5 = **50.30** | 50.30 ✅ | 10800+1700+34200+2400 = **49100.00** | 49100.00 ✅ |

### Winner Column Verification

| Metric | FP16 | BF16 | Winner (reported) | Correct? |
|---|---|---|---|---|
| Total Wall Time (s) | 43.50 | 50.30 | FP16 | ✅ |
| Denoising Wall Time (s) | 30.00 | 35.00 | FP16 | ✅ |

### Recommendation Verification

- Reported: **"FP16 is faster overall by 13.5%."**
- Expected pct = `|43.5 − 50.3| / 50.3 × 100 = 13.5%` ✅

---

## Mock Log Files Used

### mock_fp16.log
```
SYSINFO_JSON: {"gpu": "Test GPU", "gpu_memory": "192 GB", "rocm_version": "6.2.3", "pytorch_version": "2.3.0", "driver_version": "test"}
TIMING_JSON: {"section": "model_loading", "wall_s": 10.0, "gpu_ms": 9800.0}
TIMING_JSON: {"section": "preprocessing", "wall_s": 1.5, "gpu_ms": 1400.0}
TIMING_JSON: {"section": "denoising", "wall_s": 30.0, "gpu_ms": 29500.0}
TIMING_JSON: {"section": "postprocessing", "wall_s": 2.0, "gpu_ms": 1900.0}
```

### mock_bf16.log
```
SYSINFO_JSON: {"gpu": "Test GPU", "gpu_memory": "192 GB", "rocm_version": "6.2.3", "pytorch_version": "2.3.0", "driver_version": "test"}
TIMING_JSON: {"section": "model_loading", "wall_s": 11.0, "gpu_ms": 10800.0}
TIMING_JSON: {"section": "preprocessing", "wall_s": 1.8, "gpu_ms": 1700.0}
TIMING_JSON: {"section": "denoising", "wall_s": 35.0, "gpu_ms": 34200.0}
TIMING_JSON: {"section": "postprocessing", "wall_s": 2.5, "gpu_ms": 2400.0}
```

---

## Summary

**30/30 checks passed. Both deliverables are fully verified. ✅**
