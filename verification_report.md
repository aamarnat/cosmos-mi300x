# generate_report.py Verification Report

**Timestamp:** 2026-06-03T05:26:42+00:00

**Script under test:** `generate_report.py`

**Verification script:** `verify_generate_report.py`

## Commands Used

The following shell commands were executed during verification:

```bash
# Syntax check
python -c "import ast; ast.parse(open('generate_report.py').read())"

# Run verification suite (sets up synthetic data, runs generate_report.py
# multiple times with different inputs, validates all output)
python verify_generate_report.py

# Run generate_report.py directly against synthetic timing_results.json
python generate_report.py --input outputs/timing_results.json --output cosmos_benchmark_results.md

# Test missing-JSON error path
rm outputs/timing_results.json && python generate_report.py 2>&1; echo "exit=$?"
```

## Results

| # | Check | Result | Details |
|---|-------|--------|---------|
| 1 | Syntax check (`ast.parse`) | PASS ✅ | No syntax errors in `generate_report.py`. |
| 2 | Synthetic test data setup | PASS ✅ | `outputs/timing_results.json` written with all required keys (bf16, fp16, system_info with 13 fields). |
| 3 | Script exits code 0 (happy path) | PASS ✅ | `generate_report.py` exits 0, prints report path to stdout. |
| 4 | Output file exists | PASS ✅ | `cosmos_benchmark_results.md` created at repo root. |
| 5 | Title heading present | PASS ✅ | `# Cosmos 2.5 Predict 14B — AMD Instinct MI300X Benchmark Report` |
| 6 | Generated timestamp line | PASS ✅ | `Generated: 2026-06-03T05:26:42.238687` |
| 7 | System Configuration (13 fields) | PASS ✅ | All 13 rows present: GPU Name, VRAM (GB), ROCm Version, Driver Version, GFX Architecture, PyTorch Version, Python Version, Diffusers Version, Transformers Version, Flash Attention, Cosmos Git Commit, Host RAM (GB), Hostname. |
| 8 | Benchmark Configuration table | PASS ✅ | 10-row config table with all expected parameters. |
| 9 | Results — BF16 section | PASS ✅ | Timing table with 4 stages + total row, VRAM, steps/sec. |
| 10 | Results — FP16 section | PASS ✅ | Timing table with 4 stages + total row, VRAM, steps/sec. |
| 11 | Precision Comparison table | PASS ✅ | 5 metrics compared with ✅ markers on winners. |
| 12 | ROCm Compatibility Notes | PASS ✅ | Section present with VRAM headroom calculation. |
| 13 | Output Files table | PASS ✅ | 4-row table listing all output artifacts. |
| 14 | Reproduction Commands | PASS ✅ | Fenced `bash` block with 3 exact commands to reproduce. |
| 15 | Errors and Warnings section | PASS ✅ | Shows `_None — all runs completed without errors or warnings._` for clean run. |
| 16 | BF16 % calculations correct | PASS ✅ | Model Load=30.4%, Preprocess=7.6%, Denoise=61.4%, Postprocess=0.5%; sum=99.9%. |
| 17 | FP16 % calculations correct | PASS ✅ | Model Load=29.6%, Preprocess=7.6%, Denoise=62.3%, Postprocess=0.5%; sum=100.0%. |
| 18 | Timing table has `Time (s)` header | PASS ✅ | Explicit seconds unit in column header. |
| 19 | VRAM shows `GB` label | PASS ✅ | `Peak VRAM (GB)` label present. |
| 20 | Steps/sec shown explicitly | PASS ✅ | `Denoising throughput (steps/sec)` label present. |
| 21 | Failure handling: bf16 error key | PASS ✅ | BF16 section shows `**Status: FAILED**` with error in code block. |
| 22 | Failure handling: FP16 still works | PASS ✅ | FP16 section shows timing table when only bf16 fails. |
| 23 | Failure handling: Comparison graceful | PASS ✅ | Comparison table shows FP16 values with `N/A` for bf16. |
| 24 | Failure handling: Errors section lists failure | PASS ✅ | BF16 error message noted in Errors and Warnings. |
| 25 | Missing JSON: exit code 1 | PASS ✅ | `generate_report.py` exits 1 when `timing_results.json` absent. |
| 26 | Missing JSON: stderr message | PASS ✅ | `ERROR: Input file not found: outputs/timing_results.json` printed to stderr. |

## Reproduction Commands

The exact commands to reproduce the full benchmark pipeline:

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

# 3. Generate the benchmark report
python generate_report.py \
    --input outputs/timing_results.json \
    --output cosmos_benchmark_results.md

# 4. Run this verification
python verify_generate_report.py
```

## Failures and Fallbacks

No failures or fallbacks occurred during verification. All 51 individual assertions in `verify_generate_report.py` passed, covering:

- Happy-path report generation (both precisions succeed)
- Failure-mode report generation (bf16 has error key, fp16 succeeds)
- Missing-input error path (JSON file absent → exit 1 with stderr message)

## Summary

**51/51 checks passed. No failures, no fallbacks.**
