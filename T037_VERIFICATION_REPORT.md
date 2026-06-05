# T037 Verification Report

**Date:** 2026-06-05  
**Branch:** T037  
**Scope:** Verification of `run_benchmark.sh` and `generate_report.py` deliverables.

---

## run_benchmark.sh Verification

| # | Check | Result |
|---|---|---|
| 1 | bash -n run_benchmark.sh (no syntax errors) | ✅ PASS |
| 2 | Shebang is #!/bin/bash | ✅ PASS |
| 3 | set -euo pipefail is present | ✅ PASS |
| 4 | --precision fp16 invocation present | ✅ PASS |
| 5 | --precision bf16 invocation present | ✅ PASS |
| 6 | FP16 output video is .mp4 | ✅ PASS |
| 7 | BF16 output video is .mp4 | ✅ PASS |
| 8 | tee run_fp16.log is used | ✅ PASS |
| 9 | tee run_bf16.log is used | ✅ PASS |
| 10 | generate_report.py called with --fp16-log run_fp16.log --bf16-log run_bf16.log | ✅ PASS |

## generate_report.py Verification

| # | Check | Result |
|---|---|---|
| 11 | Python syntax valid (ast.parse) | ✅ PASS |
| 12 | generate_report.py runs successfully on mock logs | ✅ PASS |
| 13 | cosmos_benchmark_results.md exists | ✅ PASS |
| 14 | Title "# Cosmos 2.5 Predict 14B" present | ✅ PASS |
| 15 | ## System Information section with table | ✅ PASS |
| 16 | ### FP16 subsection with timing table | ✅ PASS |
| 17 | ### BF16 subsection with timing table | ✅ PASS |
| 18 | ## Comparison section with Winner column | ✅ PASS |
| 19 | ## Recommendation section with percentage text | ✅ PASS |
| 20 | ## Output Videos section present | ✅ PASS |
| 21 | ## Notes section present | ✅ PASS |

## Numerical Verification

| # | Check | Result | Detail |
|---|---|---|---|
| 22 | FP16 Total wall time sum correct | ✅ PASS | expected 43.50, got 43.50 |
| 23 | FP16 Total GPU time sum correct | ✅ PASS | expected 42600.00, got 42600.00 |
| 24 | BF16 Total wall time sum correct | ✅ PASS | expected 50.30, got 50.30 |
| 25 | BF16 Total GPU time sum correct | ✅ PASS | expected 49100.00, got 49100.00 |
| 26 | FP16 individual phase values correct in table | ✅ PASS |  |
| 27 | BF16 individual phase values correct in table | ✅ PASS |  |
| 28 | Winner column: Total Wall Time correctly identifies FP16 | ✅ PASS | rows found: [('| Total Wall Time (s)', '43.50', '50.30', 'FP16'), ('Denoising Wall Time (s)', '30.00', '35.00', 'FP16')] |
| 29 | Winner column: Denoising Wall Time correctly identifies FP16 | ✅ PASS | rows found: [('| Total Wall Time (s)', '43.50', '50.30', 'FP16'), ('Denoising Wall Time (s)', '30.00', '35.00', 'FP16')] |
| 30 | Recommendation percentage is correct | ✅ PASS | expected 13.5%, got 13.5% |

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

## Total Row Sum Verification

| Precision | Expected Wall (s) | Reported | Expected GPU (ms) | Reported |
|---|---|---|---|---|
| FP16 | 43.50 | 43.50 | 42600.00 | 42600.00 |
| BF16 | 50.30 | 50.30 | 49100.00 | 49100.00 |

---

## Summary

**30/30 checks passed.** Both deliverables are fully verified. ✅
