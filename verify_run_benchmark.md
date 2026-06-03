# Verification Report: `run_benchmark.py`

**Date:** 2026-06-03  
**Verified by:** automated checks  

## Summary

All 13 checks **PASSED**. The `run_benchmark.py` script meets every requirement.

---

## Check Results

| # | Check | Status |
|---|-------|--------|
| 1 | Syntax check (`ast.parse`) | ✅ PASS |
| 2 | Import structure (all 7 imports present) | ✅ PASS |
| 3 | ROCm settings (`allow_tf32 = False` after imports, line 10) | ✅ PASS |
| 4 | CLI arguments (6 args, no `--precision`; defaults correct) | ✅ PASS |
| 5 | Timing instrumentation (8 `perf_counter`, 8 `synchronize`, 4 stages) | ✅ PASS |
| 6 | GPU memory tracking (8/8 peak+avg fields across 4 stages) | ✅ PASS |
| 7 | Precision loop (`["bf16", "fp16"]`, try/except, traceback) | ✅ PASS |
| 8 | Pipeline API (all 11 sub-checks pass) | ✅ PASS |
| 9 | Frame validation (`assert len(frames) == num_frames`) | ✅ PASS |
| 10 | Video output (`mimwrite`, `.mp4`, `fps=1.0/dt`, integrity checks) | ✅ PASS |
| 11 | JSON output (`timing_results.json`, `indent=2`, `faster_precision`) | ✅ PASS |
| 12 | Cleanup (`del pipe, output`, `torch.cuda.empty_cache()`) | ✅ PASS |
| 13 | Exit code (`sys.exit(0)` on success, `sys.exit(1)` on failure) | ✅ PASS |

---

## Detailed Findings

### Check 1 – Syntax
`python -c "import ast; ast.parse(...)"` returned `Syntax OK`.

### Check 2 – Import Structure
All 7 required imports found at lines 1–7:
- `import sys, os, time, json, argparse, traceback, threading`
- `import numpy as np`
- `from PIL import Image`
- `import torch`
- `import imageio`
- `from system_info import collect_system_info`
- `from diffusers import Cosmos2_5_PredictBasePipeline`

### Check 3 – ROCm Settings
`torch.backends.cuda.matmul.allow_tf32 = False` appears at line 10, after the last import at line 7 and before any other torch usage.

### Check 4 – CLI Arguments
All 6 arguments defined: `--input` (required), `--output-dir` (default `"benchmark_output"`), `--num-frames` (default 24), `--dt` (default 0.2), `--model-path` (required), `--steps` (default 35). No `--precision` flag present.

### Check 5 – Timing Instrumentation
- 8 `time.perf_counter()` calls (start + stop × 4 stages).
- 8 `torch.cuda.synchronize()` calls (before start + before stop × 4 stages).
- All 4 stages (load, warmup, inference, save) confirmed to have sync-before-start and sync-before-stop.

### Check 6 – GPU Memory Tracking
8/8 memory fields present: `{load,warmup,infer,save}_vram_{peak,avg}`. Background `VRAMTracker` class polls `torch.cuda.memory_allocated()` and exposes `peak` and `avg` properties.

### Check 7 – Precision Loop
Iterates over `["bf16", "fp16"]` (line 215). Each iteration wrapped in `try: ... except Exception:` with `traceback.format_exc()` capture.

### Check 8 – Pipeline API
- `Cosmos2_5_PredictBasePipeline.from_pretrained(model_path, torch_dtype=..., use_safetensors=True)` ✓
- `.to("cuda")` ✓
- `pipe(image=input_image, num_frames=num_frames, guidance_scale=7.0, num_inference_steps=steps, generator=generator)` ✓
- `output.frames[0]` ✓

### Check 9 – Frame Validation
`assert len(frames) == num_frames` present after both warmup (line 124) and timed inference (line 155).

### Check 10 – Video Output
- `imageio.mimwrite(video_path, np_frames, fps=fps, format="mp4")` ✓
- `fps = 1.0 / dt` ✓
- `assert os.path.exists(video_path)` ✓
- `assert os.path.getsize(video_path) > 0` ✓

### Check 11 – JSON Output
- Written to `os.path.join(args.output_dir, "timing_results.json")` ✓
- `json.dump(report, fh, indent=2)` ✓
- `faster_precision` computed when `len(all_results) == 2` ✓

### Check 12 – Cleanup
`del pipe, output` and `torch.cuda.empty_cache()` in `finally:` block between precision runs (lines 241–244).

### Check 13 – Exit Code
`sys.exit(0)` when `all_results` is non-empty (at least one precision succeeded); `sys.exit(1)` otherwise (lines 266–269).

---

**Conclusion:** No issues found. The script is correctly implemented per all 13 verification criteria.
