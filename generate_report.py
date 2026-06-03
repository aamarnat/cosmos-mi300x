"""
generate_report.py — Generate a Markdown benchmark report from timing_results.json.

Usage:
  python generate_report.py [--input outputs/timing_results.json] [--output cosmos_benchmark_results.md]

Reads timing_results.json produced by run_benchmark.py and writes a comprehensive
Markdown report to cosmos_benchmark_results.md.
"""

import argparse
import json
import os
import sys
from datetime import datetime

# ---------------------------------------------------------------------------
# Default paths
# ---------------------------------------------------------------------------
DEFAULT_INPUT  = "outputs/timing_results.json"
DEFAULT_OUTPUT = "cosmos_benchmark_results.md"

# ---------------------------------------------------------------------------
# Helper: format the per-precision timing table
# ---------------------------------------------------------------------------

def format_timing_table(result_dict: dict) -> str:
    """
    Build a Markdown timing table from a precision result dict.

    Expected keys: model_load_s, preprocess_s, denoise_s, postprocess_s,
                   total_s, peak_vram_gb, steps_per_second, output_file (optional).

    Falls back gracefully when individual keys are absent.
    """
    def _get(key, default=0.0):
        return result_dict.get(key, default)

    total_s       = _get("total_s")
    model_load_s  = _get("model_load_s")
    preprocess_s  = _get("preprocess_s")
    denoise_s     = _get("denoise_s")
    postprocess_s = _get("postprocess_s")
    peak_vram_gb  = _get("peak_vram_gb")
    steps_per_sec = _get("steps_per_second")
    output_file   = result_dict.get("output_file", result_dict.get("video_path", "N/A"))

    def pct(stage_time):
        if total_s and total_s > 0:
            return stage_time / total_s * 100
        return 0.0

    rows = [
        ("Model Load",   model_load_s,  pct(model_load_s)),
        ("Preprocess",   preprocess_s,  pct(preprocess_s)),
        ("Denoise",      denoise_s,     pct(denoise_s)),
        ("Postprocess",  postprocess_s, pct(postprocess_s)),
    ]

    lines = []
    lines.append("| Stage | Time (s) | % of Total |")
    lines.append("|-------|----------|------------|")
    for stage, t, p in rows:
        lines.append(f"| {stage} | {t:.2f} | {p:.1f}% |")
    lines.append(f"| **Total** | **{total_s:.2f}** | **100.0%** |")

    table = "\n".join(lines)

    bullets = (
        f"\n- **Peak VRAM (GB):** {peak_vram_gb:.2f}"
        f"\n- **Denoising throughput (steps/sec):** {steps_per_sec:.2f}"
        f"\n- **Output file:** `{output_file}`"
    )

    return table + bullets

# ---------------------------------------------------------------------------
# Helper: format a failed section
# ---------------------------------------------------------------------------

def format_failed_section(error_msg: str) -> str:
    """Return a Markdown block indicating a failed precision run."""
    return f"**Status: FAILED**\n\n```\n{error_msg}\n```"

# ---------------------------------------------------------------------------
# Helper: dispatch per-precision section
# ---------------------------------------------------------------------------

def format_result_section(precision_label: str, result_dict: dict) -> str:
    """
    Return the Markdown body for one precision result section.
    Dispatches to format_timing_table or format_failed_section.
    """
    if result_dict is None:
        return format_failed_section("No result data available for this precision.")
    if "error" in result_dict:
        return format_failed_section(result_dict["error"])
    return format_timing_table(result_dict)

# ---------------------------------------------------------------------------
# Helper: precision comparison table
# ---------------------------------------------------------------------------

def format_comparison_table(bf16_result: dict | None, fp16_result: dict | None,
                             timing_results: dict) -> str:
    """
    Build the Precision Comparison table.

    Metrics compared: Total Time, Model Load, Denoising, Peak VRAM, Steps/sec.
    Marks the faster/lower value with ✅.
    """
    bf16_ok = bf16_result is not None and "error" not in bf16_result
    fp16_ok = fp16_result is not None and "error" not in fp16_result

    if not bf16_ok and not fp16_ok:
        return "_Both precisions failed — comparison not available._"

    # Determine faster_precision
    faster_precision = timing_results.get("faster_precision")
    if faster_precision is None and bf16_ok and fp16_ok:
        bf16_total = bf16_result.get("total_s", 0.0)
        fp16_total = fp16_result.get("total_s", 0.0)
        faster_precision = "bf16" if bf16_total <= fp16_total else "fp16"

    def _get(result, key):
        return result.get(key) if result else None

    def _check(bf_val, fp_val, lower_is_better=True):
        """Return (bf16_str, fp16_str) with ✅ on the winner."""
        if bf_val is None and fp_val is None:
            return "N/A", "N/A"
        if bf_val is None:
            return "N/A", f"{fp_val:.2f} ✅"
        if fp_val is None:
            return f"{bf_val:.2f} ✅", "N/A"
        if lower_is_better:
            winner = "bf16" if bf_val <= fp_val else "fp16"
        else:
            winner = "bf16" if bf_val >= fp_val else "fp16"
        bf_str = f"{bf_val:.2f}" + (" ✅" if winner == "bf16" else "")
        fp_str = f"{fp_val:.2f}" + (" ✅" if winner == "fp16" else "")
        return bf_str, fp_str

    metrics = [
        ("Total Time (s)",       "total_s",         True),
        ("Model Load (s)",       "model_load_s",    True),
        ("Denoising (s)",        "denoise_s",       True),
        ("Peak VRAM (GB)",       "peak_vram_gb",    True),
        ("Steps/sec",            "steps_per_second",False),
    ]

    header = "| Metric | BF16 | FP16 |"
    sep    = "|--------|------|------|"
    rows   = [header, sep]

    for label, key, lower_better in metrics:
        bf_val = _get(bf16_result, key) if bf16_ok else None
        fp_val = _get(fp16_result, key) if fp16_ok else None
        if bf_val is None and fp_val is None:
            continue
        bf_str, fp_str = _check(bf_val, fp_val, lower_is_better=lower_better)
        rows.append(f"| {label} | {bf_str} | {fp_str} |")

    table = "\n".join(rows)

    # Speedup line
    speedup_line = ""
    if bf16_ok and fp16_ok:
        bf16_total = bf16_result.get("total_s", 0.0)
        fp16_total = fp16_result.get("total_s", 0.0)
        max_total  = max(bf16_total, fp16_total)
        if max_total > 0:
            speedup_pct = abs(bf16_total - fp16_total) / max_total * 100
            speedup_line = (
                f"\n\n**Recommendation:** `{faster_precision}` is the faster precision, "
                f"approximately **{speedup_pct:.1f}%** faster on total wall-clock time."
            )
    elif bf16_ok:
        speedup_line = "\n\n**Recommendation:** Only `bf16` completed successfully; use `bf16`."
    else:
        speedup_line = "\n\n**Recommendation:** Only `fp16` completed successfully; use `fp16`."

    return table + speedup_line

# ---------------------------------------------------------------------------
# Helper: collect errors / warnings / fallbacks
# ---------------------------------------------------------------------------

def collect_errors(timing_results: dict) -> str | None:
    """
    Scan timing_results for error keys, warnings, or fallbacks in any precision result.
    Returns a formatted Markdown list, or None if all clean.
    """
    issues = []

    # Top-level errors dict (from run_benchmark.py)
    top_errors = timing_results.get("errors", {})
    if isinstance(top_errors, dict):
        for precision, err in top_errors.items():
            if err:
                err_str = err.strip() if isinstance(err, str) else str(err)
                issues.append(f"**{precision.upper()} run failed:**\n  ```\n  {err_str}\n  ```")

    # Build a lookup from precision label -> result dict.
    # run_benchmark.py stores results in a "results" list; we also accept
    # flat "bf16"/"fp16" top-level keys.
    per_precision: dict[str, dict] = {}
    for precision in ("bf16", "fp16"):
        if precision in timing_results and isinstance(timing_results[precision], dict):
            per_precision[precision] = timing_results[precision]

    if not per_precision:
        results_list = timing_results.get("results", [])
        if isinstance(results_list, list):
            for r in results_list:
                if isinstance(r, dict):
                    prec = r.get("precision", "")
                    if prec in ("bf16", "fp16"):
                        per_precision[prec] = r

    # Scan each per-precision result dict for error / warnings / fallbacks
    for precision in ("bf16", "fp16"):
        res = per_precision.get(precision)
        if res is None:
            continue
        if "error" in res:
            issues.append(f"**{precision.upper()} result error:** {res['error']}")
        for warn in res.get("warnings", []):
            issues.append(f"**{precision.upper()} warning:** {warn}")
        for fb in res.get("fallbacks", []):
            issues.append(f"**{precision.upper()} fallback:** {fb}")

    # Also scan top-level warnings / fallbacks
    for warn in timing_results.get("warnings", []):
        issues.append(f"**Warning:** {warn}")
    for fb in timing_results.get("fallbacks", []):
        issues.append(f"**Fallback:** {fb}")

    if not issues:
        return None

    return "\n".join(f"- {item}" for item in issues)

# ---------------------------------------------------------------------------
# System Configuration table
# ---------------------------------------------------------------------------

def _format_system_table(system_info: dict) -> str:
    gpu  = system_info.get("gpu",      {})
    sw   = system_info.get("software", {})
    host = system_info.get("host",     {})

    vram_gb = gpu.get("vram_gb", 0.0)
    ram_gb  = host.get("ram_gb", 0.0)

    flash_attn = sw.get("flash_attn_version", "not installed")

    rows = [
        ("GPU Name",             gpu.get("name",            "unknown")),
        ("VRAM (GB)",            f"{float(vram_gb):.1f}"),
        ("ROCm Version",         gpu.get("rocm_version",    "unknown")),
        ("Driver Version",       gpu.get("driver_version",  "unknown")),
        ("GFX Architecture",     gpu.get("gfx_version",     "unknown")),
        ("PyTorch Version",      sw.get("pytorch_version",  "unknown")),
        ("Python Version",       sw.get("python_version",   "unknown")),
        ("Diffusers Version",    sw.get("diffusers_version","unknown")),
        ("Transformers Version", sw.get("transformers_version", "unknown")),
        ("Flash Attention",      flash_attn),
        ("Cosmos Git Commit",    sw.get("cosmos_git_commit","unknown")),
        ("Host RAM (GB)",        f"{float(ram_gb):.1f}"),
        ("Hostname",             host.get("hostname",       "unknown")),
    ]

    lines = ["| Parameter | Value |", "|-----------|-------|"]
    for param, value in rows:
        lines.append(f"| {param} | {value} |")
    return "\n".join(lines)

# ---------------------------------------------------------------------------
# Benchmark Configuration table
# ---------------------------------------------------------------------------

def _format_benchmark_config(config: dict | None) -> str:
    cfg = config or {}
    rows = [
        ("Input Image",      cfg.get("input_image",   "assets/ball_on_table.png")),
        ("Model",            cfg.get("model",         "nvidia/Cosmos-2.5-Predict-14B")),
        ("Inference Path",   cfg.get("inference_path","Cosmos2_5_PredictBasePipeline")),
        ("Output Frames",    str(cfg.get("num_frames", 24))),
        ("Frame Interval",   f"{cfg.get('dt', 0.2)} s"),
        ("Video Duration",   f"{cfg.get('num_frames', 24) * cfg.get('dt', 0.2):.1f} s"),
        ("Output FPS",       str(int(round(1.0 / cfg.get("dt", 0.2))))),
        ("Denoising Steps",  str(cfg.get("steps", 35))),
        ("Guidance Scale",   str(cfg.get("guidance_scale", 7.0))),
        ("Random Seed",      str(cfg.get("seed", 42))),
    ]
    lines = ["| Parameter | Value |", "|-----------|-------|"]
    for param, value in rows:
        lines.append(f"| {param} | {value} |")
    return "\n".join(lines)

# ---------------------------------------------------------------------------
# ROCm Compatibility Notes — one dynamic line
# ---------------------------------------------------------------------------

def _format_rocm_notes(bf16_result: dict | None, fp16_result: dict | None) -> str:
    # Pick highest peak VRAM from whichever precision(s) succeeded
    peak_candidates = []
    for res in (bf16_result, fp16_result):
        if res and "error" not in res:
            v = res.get("peak_vram_gb")
            if v is not None:
                peak_candidates.append(float(v))

    if peak_candidates:
        peak_vram = max(peak_candidates)
    else:
        peak_vram = 0.0

    free_gb = 192 - peak_vram

    notes = f"""\
- AMD Instinct MI300X is supported via ROCm; CUDA ops are mapped through the HIP compatibility layer.
- Both `bf16` and `fp16` precisions are supported natively on gfx942.
- Flash Attention (if installed) accelerates the attention kernels on ROCm.
- Approximately **~{free_gb:.0f} GB free of 192 GB** VRAM headroom remains after peak usage ({peak_vram:.2f} GB used).
- Use `HIP_VISIBLE_DEVICES` to select specific GPUs when running in multi-GPU nodes.
- Ensure `rocm-smi` is on your PATH for system info collection and diagnostics."""

    return notes

# ---------------------------------------------------------------------------
# Output Files table (static)
# ---------------------------------------------------------------------------

def _format_output_files_table() -> str:
    rows = [
        ("`outputs/timing_results.json`",         "Raw timing and system info in JSON format"),
        ("`outputs/output_bf16.mp4`",              "Generated video (BF16 precision)"),
        ("`outputs/output_fp16.mp4`",              "Generated video (FP16 precision)"),
        ("`cosmos_benchmark_results.md`",          "This Markdown benchmark report"),
    ]
    lines = ["| File | Description |", "|------|-------------|"]
    for fname, desc in rows:
        lines.append(f"| {fname} | {desc} |")
    return "\n".join(lines)

# ---------------------------------------------------------------------------
# Reproduction Commands section
# ---------------------------------------------------------------------------

def _format_reproduction_commands() -> str:
    return """\
```bash
# 1. Generate the input image
python generate_input_image.py

# 2. Run the benchmark (bf16 + fp16)
python run_benchmark.py \\
    --input assets/ball_on_table.png \\
    --model-path nvidia/Cosmos-2.5-Predict-14B \\
    --output-dir outputs \\
    --num-frames 24 \\
    --dt 0.2 \\
    --steps 35

# 3. Generate this report
python generate_report.py \\
    --input outputs/timing_results.json \\
    --output cosmos_benchmark_results.md
```"""

# ---------------------------------------------------------------------------
# Resolve per-precision result dicts from JSON
# ---------------------------------------------------------------------------

def _resolve_results(timing_results: dict):
    """
    Return (bf16_result, fp16_result) dicts from the timing_results JSON.

    run_benchmark.py stores results as a list under "results"; we also accept
    flat "bf16" / "fp16" top-level keys for flexibility.
    """
    bf16_result = timing_results.get("bf16")
    fp16_result = timing_results.get("fp16")

    if bf16_result is None and fp16_result is None:
        # Unpack from the "results" list
        results_list = timing_results.get("results", [])
        for r in results_list:
            prec = r.get("precision", "")
            if prec == "bf16":
                bf16_result = _normalise_result(r)
            elif prec == "fp16":
                fp16_result = _normalise_result(r)

        # Also incorporate any top-level errors list
        top_errors = timing_results.get("errors", {})
        if "bf16" in top_errors and top_errors["bf16"] and bf16_result is None:
            bf16_result = {"error": top_errors["bf16"]}
        if "fp16" in top_errors and top_errors["fp16"] and fp16_result is None:
            fp16_result = {"error": top_errors["fp16"]}

    return bf16_result, fp16_result


def _normalise_result(r: dict) -> dict:
    """
    Translate run_benchmark.py key names into the canonical names expected by
    the formatting helpers:
      load_time_s         -> model_load_s
      preprocess_time_s   -> preprocess_s
      denoise_time_s      -> denoise_s
      postprocess_time_s  -> postprocess_s
      denoise_vram_peak   -> peak_vram_gb  (bytes -> GB)
    """
    out = dict(r)

    def _bytes_to_gb(b):
        return b / (1024 ** 3) if b else 0.0

    # Timing remapping
    for src, dst in [
        ("load_time_s",        "model_load_s"),
        ("preprocess_time_s",  "preprocess_s"),
        ("denoise_time_s",     "denoise_s"),
        ("postprocess_time_s", "postprocess_s"),
    ]:
        if src in r and dst not in out:
            out[dst] = r[src]

    # Peak VRAM — use denoise phase as representative peak (highest workload)
    if "peak_vram_gb" not in out:
        vram_peak_bytes = max(
            r.get("load_vram_peak",       0),
            r.get("preprocess_vram_peak", 0),
            r.get("denoise_vram_peak",    0),
            r.get("postprocess_vram_peak",0),
        )
        out["peak_vram_gb"] = _bytes_to_gb(vram_peak_bytes)

    # Total
    if "total_s" not in out:
        out["total_s"] = (
            out.get("model_load_s",  0.0)
            + out.get("preprocess_s",0.0)
            + out.get("denoise_s",   0.0)
            + out.get("postprocess_s",0.0)
        )

    # Steps/sec  (steps / denoise_time_s)
    if "steps_per_second" not in out:
        denoise_t = out.get("denoise_s", 0.0)
        steps     = r.get("steps", 35)
        out["steps_per_second"] = steps / denoise_t if denoise_t > 0 else 0.0

    # Output file path
    if "output_file" not in out and "video_path" in r:
        out["output_file"] = r["video_path"]

    return out

# ---------------------------------------------------------------------------
# Main report assembly
# ---------------------------------------------------------------------------

def build_report(timing_results: dict, system_info: dict) -> str:
    bf16_result, fp16_result = _resolve_results(timing_results)
    config = timing_results.get("config")

    sections = []

    # Title
    sections.append(
        "# Cosmos 2.5 Predict 14B — AMD Instinct MI300X Benchmark Report\n"
        f"\nGenerated: {datetime.now().isoformat()}"
    )

    # System Configuration
    sections.append(
        "## System Configuration\n\n"
        + _format_system_table(system_info)
    )

    # Benchmark Configuration
    sections.append(
        "## Benchmark Configuration\n\n"
        + _format_benchmark_config(config)
    )

    # Results — BF16
    sections.append(
        "## Results — BF16\n\n"
        + format_result_section("bf16", bf16_result)
    )

    # Results — FP16
    sections.append(
        "## Results — FP16\n\n"
        + format_result_section("fp16", fp16_result)
    )

    # Precision Comparison
    sections.append(
        "## Precision Comparison\n\n"
        + format_comparison_table(bf16_result, fp16_result, timing_results)
    )

    # ROCm Compatibility Notes
    sections.append(
        "## ROCm Compatibility Notes\n\n"
        + _format_rocm_notes(bf16_result, fp16_result)
    )

    # Output Files
    sections.append(
        "## Output Files\n\n"
        + _format_output_files_table()
    )

    # Reproduction Commands
    sections.append(
        "## Reproduction Commands\n\n"
        + _format_reproduction_commands()
    )

    # Errors and Warnings
    errors_section = collect_errors(timing_results)
    sections.append(
        "## Errors and Warnings\n\n"
        + (errors_section if errors_section is not None else "_None — all runs completed without errors or warnings._")
    )

    return "\n\n---\n\n".join(sections) + "\n"

# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main(input_path: str = DEFAULT_INPUT, output_path: str = DEFAULT_OUTPUT):
    # --- Load JSON ---
    if not os.path.exists(input_path):
        print(
            f"ERROR: Input file not found: {input_path}\n"
            "Run run_benchmark.py first to generate timing_results.json.",
            file=sys.stderr,
        )
        sys.exit(1)

    try:
        with open(input_path, "r") as fh:
            timing_results = json.load(fh)
    except json.JSONDecodeError as exc:
        print(
            f"ERROR: Failed to parse JSON from {input_path}:\n  {exc}",
            file=sys.stderr,
        )
        sys.exit(1)
    except OSError as exc:
        print(
            f"ERROR: Cannot read {input_path}:\n  {exc}",
            file=sys.stderr,
        )
        sys.exit(1)

    if not isinstance(timing_results, dict):
        print(
            f"ERROR: Expected a JSON object at the top level of {input_path}, "
            f"got {type(timing_results).__name__}.",
            file=sys.stderr,
        )
        sys.exit(1)

    # --- System info resolution ---
    system_info = timing_results.get("system_info")
    if not system_info:
        print(
            "INFO: system_info not found in JSON — collecting from the current host …",
            file=sys.stderr,
        )
        try:
            from system_info import collect_system_info
            system_info = collect_system_info()
        except ImportError as exc:
            print(
                f"ERROR: Could not import system_info module: {exc}\n"
                "Ensure system_info.py is in the same directory as generate_report.py.",
                file=sys.stderr,
            )
            sys.exit(1)
        except Exception as exc:
            print(
                f"WARNING: system_info collection raised an unexpected error: {exc}\n"
                "Continuing with empty system info.",
                file=sys.stderr,
            )
            system_info = {}

    # --- Build report ---
    report_md = build_report(timing_results, system_info)

    # --- Write output ---
    try:
        with open(output_path, "w") as fh:
            fh.write(report_md)
    except OSError as exc:
        print(
            f"ERROR: Cannot write report to {output_path}:\n  {exc}",
            file=sys.stderr,
        )
        sys.exit(1)

    abs_output = os.path.abspath(output_path)
    print(f"Report written to: {abs_output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Generate a Markdown benchmark report from timing_results.json."
    )
    parser.add_argument(
        "--input",
        default=DEFAULT_INPUT,
        help=f"Path to timing_results.json (default: {DEFAULT_INPUT})",
    )
    parser.add_argument(
        "--output",
        default=DEFAULT_OUTPUT,
        help=f"Path for the output Markdown report (default: {DEFAULT_OUTPUT})",
    )
    args = parser.parse_args()
    main(input_path=args.input, output_path=args.output)
