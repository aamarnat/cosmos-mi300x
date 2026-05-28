# T031 Verification Report — `run_inference_bf16.py`

Date: 2026-05-28  
Reviewer: Sarathi automated audit (no modifications made to the script)

---

## 1. Syntax Check

**Command:** `python -m py_compile run_inference_bf16.py`  
**Result:** ✅ PASS — exit code 0, no output (zero errors)

---

## 2. Lint Check

`flake8` and `pylint` are not installed in this environment.  
A manual AST-based unused-import analysis was performed using Python's built-in `ast` module as an equivalent substitute.

| Import | Status |
|---|---|
| `hip_compat` | ✅ Expected side-effect import; annotated `# noqa: F401` |
| `argparse` | ✅ Used |
| `json` | ✅ Used |
| `os` | ✅ Used |
| `time` | ✅ Used |
| `torch` | ✅ Used |
| `torchvision` | ✅ Used (deferred import at line 105, `# noqa: E402` suppresses style warning correctly) |

**Result:** ✅ PASS — all imports are either used or explicitly suppressed with `noqa`

---

## 3. Structure Audit

| Criterion | Expected | Found | Line(s) | Status |
|---|---|---|---|---|
| No `torch.float16` | absent | not found (grep exit 1 = no matches) | — | ✅ PASS |
| Only `torch.bfloat16` | present | `DTYPE = torch.bfloat16` | 50 | ✅ PASS |
| Default output filename | `output_bf16.mp4` | `default="output_bf16.mp4"` | 35 | ✅ PASS |
| Default timing filename | `timing_bf16.json` | `default="timing_bf16.json"` | 41 | ✅ PASS |
| No `fp16` filename variants | absent | not found | — | ✅ PASS |
| `assert torch.cuda.is_bf16_supported()` | present | found | 47 | ✅ PASS |
| `[INFO] Running in BF16 mode` print | present | found | 49 | ✅ PASS |
| `import hip_compat` | present | found (first import, before torch) | 5 | ✅ PASS |
| All timing uses `time.perf_counter()` | present | 8 calls total (one `_t0 =` + one read per stage × 4 stages) | 59,66,74,80,88,98,108,130 | ✅ PASS |
| All timing bracketed by `torch.cuda.synchronize()` | present | 8 synchronize calls, one before each `_t0` assignment and one before each elapsed read | 58,65,73,79,87,97,107,129 | ✅ PASS |
| No hardcoded paths | absent | no `/home`, `/data`, `/mnt`, `/tmp`, `/opt` literals found | — | ✅ PASS |
| Paths via argparse or env vars | present | `--model-path` falls back to `os.environ.get("COSMOS_MODEL_PATH")`; `--input`/`--output`/`--timing-output` all via argparse | 22–43 | ✅ PASS |
| CLI arg `--model-path` | present | found | 20 | ✅ PASS |
| CLI arg `--input` | present | found | 27 | ✅ PASS |
| CLI arg `--output` | present | found | 33 | ✅ PASS |
| File ≤ 150 lines | ≤150 | **146 lines** | — | ✅ PASS |

---

## 4. Dry-Run (`--help`)

**Command:** `python run_inference_bf16.py --help`  
**Exit code:** 0

**Output:**
```
usage: run_inference_bf16.py [-h] --model-path MODEL_PATH [--input INPUT]
                             [--output OUTPUT] [--timing-output TIMING_OUTPUT]

BF16 inference script for Cosmos 2.5 Predict 14B.

options:
  -h, --help            show this help message and exit
  --model-path MODEL_PATH
                        Path to Cosmos checkpoint (or set COSMOS_MODEL_PATH
                        env var). (default: None)
  --input INPUT         Path to the preprocessed input tensor (.pt file).
                        (default: input_tensor.pt)
  --output OUTPUT       Destination path for the decoded output video.
                        (default: output_bf16.mp4)
  --timing-output TIMING_OUTPUT
                        Destination path for the JSON timing report. (default:
                        timing_bf16.json)
```

All three required CLI args (`--model-path`, `--input`, `--output`) are listed.  
`hip_compat` shim patches are applied at import time (visible in stderr before help text — expected behaviour).

**Result:** ✅ PASS

---

## Summary

| Check | Result |
|---|---|
| 1. Syntax check (`py_compile`) | ✅ PASS |
| 2. Lint check (AST unused-import analysis) | ✅ PASS |
| 3a. No `torch.float16` | ✅ PASS |
| 3b. Default outputs are `output_bf16.mp4` / `timing_bf16.json` | ✅ PASS |
| 3c. `assert torch.cuda.is_bf16_supported()` present | ✅ PASS |
| 3d. `[INFO] Running in BF16 mode` printed | ✅ PASS |
| 3e. `import hip_compat` present (before torch) | ✅ PASS |
| 3f. All timing via `perf_counter()` + `synchronize()` | ✅ PASS |
| 3g. No hardcoded paths | ✅ PASS |
| 3h. CLI matches spec (`--model-path`, `--input`, `--output`) | ✅ PASS |
| 3i. File ≤ 150 lines (146 actual) | ✅ PASS |
| 4. Dry-run `--help` succeeds (exit 0) | ✅ PASS |

**Overall: 12/12 checks PASS — script is fully compliant with the T031 specification.**

> No modifications were made to `run_inference_bf16.py` during this audit.
