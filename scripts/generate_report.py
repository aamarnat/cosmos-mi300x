#!/usr/bin/env python3
"""
generate_report.py — Benchmark report generator for Cosmos-2.5 MI300X runs
===========================================================================
Reads the timing JSON files produced by run_inference.py and generates a
comprehensive Markdown benchmark report.

Usage
-----
    python scripts/generate_report.py \
        --output-dir outputs/ \
        --report-path outputs/benchmark_report.md
"""

import argparse
import glob
import json
import os
import sys
from pathlib import Path

import torch


# ── Section 1: System information ─────────────────────────────────────────

def get_system_info() -> dict:
    """Collect GPU name, memory, driver version, ROCm version, PyTorch version."""
    info: dict = {"pytorch_version": torch.__version__}

    # ROCm / CUDA version
    if hasattr(torch.version, "hip") and torch.version.hip is not None:
        info["rocm_version"] = torch.version.hip
        info["driver_version"] = torch.version.hip
    else:
        info["rocm_version"] = "N/A"
        info["driver_version"] = getattr(torch.version, "cuda", "N/A")

    if torch.cuda.is_available():
        info["gpu_name"] = torch.cuda.get_device_name(0)
        props = torch.cuda.get_device_properties(0)
        info["gpu_memory_gb"] = round(props.total_memory / (1024 ** 3), 2)
    else:
        info["gpu_name"] = "N/A"
        info["gpu_memory_gb"] = 0.0

    return info


# ── Section 2: Timing JSON loader ─────────────────────────────────────────

def load_latest_timing(output_dir: str, precision: str) -> dict:
    """Glob for timing_{precision}_*.json, sort, and load the latest file.

    Parameters
    ----------
    output_dir : str
        Directory that contains the timing JSON files.
    precision : str
        One of 'bf16' or 'fp16'.

    Returns
    -------
    dict
        Parsed JSON contents of the most recent matching file.

    Raises
    ------
    FileNotFoundError
        If no matching timing JSON files are found.
    """
    pattern = os.path.join(output_dir, f"timing_{precision}_*.json")
    matches = sorted(glob.glob(pattern))
    if not matches:
        raise FileNotFoundError(
            f"No timing JSON files found for precision '{precision}' "
            f"in directory: {output_dir}\n"
            f"  (searched pattern: {pattern})\n"
            f"  Run run_inference.py first to generate timing data."
        )
    return json.loads(Path(matches[-1]).read_text(encoding="utf-8"))


# ── Section 3: ASCII / Markdown table helpers ──────────────────────────────

def ascii_step_table(step_times: list, max_rows: int = 10) -> str:
    """Format per-step timing as a Markdown table with strided sampling.

    Parameters
    ----------
    step_times : list of float
        Per-step durations in seconds.
    max_rows : int
        Maximum number of rows to include (uses stride to sub-sample).

    Returns
    -------
    str
        Markdown-formatted table.
    """
    if not step_times:
        return "_No step timing data available._"

    total = len(step_times)
    stride = max(1, total // max_rows)
    indices = list(range(0, total, stride))[:max_rows]

    lines = [
        "| Step | Time (s) | Cumulative (s) |",
        "|-----:|---------:|---------------:|",
    ]
    cumulative = 0.0
    for i in range(total):
        cumulative += step_times[i]
        if i in indices:
            lines.append(f"| {i + 1:>4} | {step_times[i]:>8.4f} | {cumulative:>14.4f} |")

    return "\n".join(lines)


# ── Section 4: Report generator ───────────────────────────────────────────

def generate_report(output_dir: str, report_path: str) -> None:
    """Produce a full Markdown benchmark report.

    Sections
    --------
    1. System Information table
    2. Generation Parameters table
    3. Phase Breakdown comparison table (BF16 vs FP16 columns)
    4. Precision Comparison section with winner / speedup calculation
    5. Per-step timing tables for each precision
    6. Output Files table with video paths and sizes
    7. Warnings / Fallbacks section
    8. ROCm Compatibility notes

    Parameters
    ----------
    output_dir : str
        Directory containing timing JSONs and output videos.
    report_path : str
        Destination path for the generated Markdown report.
    """
    # ── Load timing data ──────────────────────────────────────────────────
    timings: dict = {}
    missing: list = []
    for prec in ("bf16", "fp16"):
        try:
            timings[prec] = load_latest_timing(output_dir, prec)
        except FileNotFoundError:
            missing.append(prec)

    if len(missing) == 2:
        sys.exit(
            "ERROR: No timing JSON files found for either precision (bf16 / fp16) "
            f"in '{output_dir}'.\n"
            "Run run_inference.py for at least one precision before generating the report."
        )

    # Use whichever is available to populate shared fields
    primary = timings.get("bf16") or timings.get("fp16")
    sys_info = primary.get("system_info", get_system_info())

    # ── Build report lines ────────────────────────────────────────────────
    lines: list = []

    lines += [
        "# Cosmos 2.5 MI300X Benchmark Report",
        "",
        "---",
        "",
        "## System Information",
        "",
        "| Property | Value |",
        "|----------|-------|",
        f"| GPU Name | {sys_info.get('gpu_name', 'N/A')} |",
        f"| GPU Memory (GB) | {sys_info.get('gpu_memory_gb', 'N/A')} |",
        f"| Driver / ROCm Version | {sys_info.get('driver_version', sys_info.get('rocm_version', 'N/A'))} |",
        f"| ROCm Version | {sys_info.get('rocm_version', 'N/A')} |",
        f"| PyTorch Version | {sys_info.get('pytorch_version', 'N/A')} |",
        "",
        "---",
        "",
        "## Generation Parameters",
        "",
        "| Parameter | Value |",
        "|-----------|-------|",
        f"| Number of Frames | {primary.get('num_frames', 'N/A')} |",
        f"| Number of Steps | {primary.get('num_steps', 'N/A')} |",
        f"| Seed | {primary.get('seed', 'N/A')} |",
        "",
        "---",
        "",
        "## Phase Breakdown",
        "",
        "| Phase | BF16 (s) | FP16 (s) |",
        "|-------|:--------:|:--------:|",
    ]

    phase_keys = [
        ("Phase 1 — Model Loading",   "phase1_model_load_s"),
        ("Phase 2 — Preprocessing",   "phase2_preprocess_s"),
        ("Phase 3 — Denoising",       "phase3_denoise_s"),
        ("Phase 4 — Postprocessing",  "phase4_postprocess_s"),
        ("**Total**",                 "total_time_s"),
    ]
    for label, key in phase_keys:
        bf_val = f"{timings['bf16'][key]:.4f}" if "bf16" in timings else "—"
        fp_val = f"{timings['fp16'][key]:.4f}" if "fp16" in timings else "—"
        lines.append(f"| {label} | {bf_val} | {fp_val} |")

    lines += ["", "---", "", "## Precision Comparison", ""]

    if "bf16" in timings and "fp16" in timings:
        bf_total = timings["bf16"]["total_time_s"]
        fp_total = timings["fp16"]["total_time_s"]
        if bf_total <= fp_total:
            winner = "BF16"
            speedup = fp_total / bf_total if bf_total > 0 else float("inf")
        else:
            winner = "FP16"
            speedup = bf_total / fp_total if fp_total > 0 else float("inf")
        lines += [
            f"- **Winner:** {winner}",
            f"- **Speedup:** {speedup:.3f}×",
            f"- BF16 total: {bf_total:.4f}s",
            f"- FP16 total: {fp_total:.4f}s",
        ]
    else:
        available = list(timings.keys())[0]
        lines.append(
            f"_Only {available.upper()} data available — "
            f"run both precisions for a comparison._"
        )

    lines += ["", "---", ""]

    for prec in ("bf16", "fp16"):
        if prec not in timings:
            continue
        step_times = timings[prec].get("step_times", [])
        lines += [
            f"## Per-Step Timing — {prec.upper()}",
            "",
            ascii_step_table(step_times),
            "",
        ]

    lines += ["---", "", "## Output Files", "", "| Precision | Path | Size (MB) |",
              "|-----------|------|:---------:|"]
    for prec in ("bf16", "fp16"):
        if prec not in timings:
            continue
        vpath = timings[prec].get("video_path", "N/A")
        vsize = timings[prec].get("file_size_mb", "N/A")
        lines.append(f"| {prec.upper()} | `{vpath}` | {vsize} |")

    lines += [
        "",
        "---",
        "",
        "## Warnings / Fallbacks",
        "",
        "- If FP16 was used, note that Cosmos-2.5 natively targets BF16; "
        "FP16 weights are cast at runtime and may introduce numerical differences.",
        "- Frame count mismatches or pixel-value range warnings are emitted by "
        "`run_inference.py` and recorded in the terminal output.",
        "",
        "---",
        "",
        "## ROCm Compatibility Notes",
        "",
        "- Tested on AMD Instinct MI300X with ROCm 6.x.",
        "- BF16 is natively supported on MI300X and is the recommended precision.",
        "- FP16 is supported but may yield lower numerical fidelity.",
        "- Ensure `torch.cuda.is_bf16_supported()` returns `True` before using BF16.",
        "",
    ]

    # ── Write report ──────────────────────────────────────────────────────
    os.makedirs(os.path.dirname(os.path.abspath(report_path)), exist_ok=True)
    Path(report_path).write_text("\n".join(lines), encoding="utf-8")
    print(f"Report written → {report_path}")


# ── Section 5: CLI entry point ─────────────────────────────────────────────

def main() -> None:
    """Parse CLI arguments and generate the benchmark report."""
    parser = argparse.ArgumentParser(
        description="Generate a Markdown benchmark report from Cosmos-2.5 timing JSONs.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--output-dir",
        default="outputs",
        type=str,
        help="Directory containing timing_*.json files and output videos.",
    )
    parser.add_argument(
        "--report-path",
        default="outputs/benchmark_report.md",
        type=str,
        help="Destination path for the generated Markdown report.",
    )
    args = parser.parse_args()
    generate_report(args.output_dir, args.report_path)


if __name__ == "__main__":
    main()
