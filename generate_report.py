#!/usr/bin/env python3
"""Generate a Markdown benchmark report from FP16 and BF16 Cosmos timing logs."""

import argparse
import json
import os
import sys


REQUIRED_SECTIONS = ["model_loading", "preprocessing", "denoising", "postprocessing"]

SECTION_LABELS = {
    "model_loading": "Model Loading",
    "preprocessing": "Preprocessing",
    "denoising": "Denoising",
    "postprocessing": "Postprocessing",
}


def parse_log(path, label):
    """Parse a timing log file and return (timings_dict, sysinfo_dict).

    *timings* maps section name -> {"wall_s": float, "gpu_ms": float}.
    *sysinfo* is the raw dict from SYSINFO_JSON (or None).
    """
    if not os.path.isfile(path):
        sys.exit(f"Error: {label} log file does not exist: {path}")
    try:
        with open(path, "r") as fh:
            lines = fh.readlines()
    except OSError as exc:
        sys.exit(f"Error: cannot read {label} log file {path}: {exc}")

    timings = {}
    sysinfo = None

    for line in lines:
        stripped = line.strip()
        if stripped.startswith("TIMING_JSON: "):
            payload = stripped[len("TIMING_JSON: "):]
            obj = json.loads(payload)
            section = obj["section"]
            timings[section] = {
                "wall_s": float(obj["wall_s"]),
                "gpu_ms": float(obj["gpu_ms"]),
            }
        elif stripped.startswith("SYSINFO_JSON: "):
            payload = stripped[len("SYSINFO_JSON: "):]
            sysinfo = json.loads(payload)

    if len(timings) == 0:
        sys.exit(f"Error: no TIMING_JSON lines found in {label} log file {path}")

    for sec in REQUIRED_SECTIONS:
        if sec not in timings:
            print(
                f"Warning: section '{sec}' missing from {label} log; using 0.0",
                file=sys.stderr,
            )
            timings[sec] = {"wall_s": 0.0, "gpu_ms": 0.0}

    return timings, sysinfo


def _fallback_sysinfo():
    """Try to collect system info via torch; return dict with N/A fallbacks."""
    info = {
        "gpu": "N/A",
        "gpu_memory": "N/A",
        "rocm_version": "N/A",
        "pytorch_version": "N/A",
        "driver_version": "N/A",
    }
    try:
        import torch

        if torch.cuda.is_available():
            info["gpu"] = torch.cuda.get_device_name(0)
            mem_bytes = torch.cuda.get_device_properties(0).total_mem
            info["gpu_memory"] = f"{mem_bytes / (1024**3):.1f} GB"
        info["pytorch_version"] = torch.__version__
        hip_version = getattr(torch.version, "hip", None)
        if hip_version:
            info["rocm_version"] = hip_version
    except Exception:
        pass
    return info


def _fmt(val):
    """Format a float to 2 decimal places."""
    return f"{val:.2f}"


def _total(timings):
    """Sum wall_s and gpu_ms across required sections."""
    wall = sum(timings[s]["wall_s"] for s in REQUIRED_SECTIONS)
    gpu = sum(timings[s]["gpu_ms"] for s in REQUIRED_SECTIONS)
    return wall, gpu


def _timing_table(timings):
    """Return a Markdown table string for one precision's timings."""
    lines = []
    lines.append("| Phase | Wall Time (s) | GPU Time (ms) |")
    lines.append("|---|---|---|")
    for sec in REQUIRED_SECTIONS:
        label = SECTION_LABELS[sec]
        w = timings[sec]["wall_s"]
        g = timings[sec]["gpu_ms"]
        lines.append(f"| {label} | {_fmt(w)} | {_fmt(g)} |")
    total_w, total_g = _total(timings)
    lines.append(f"| **Total** | {_fmt(total_w)} | {_fmt(total_g)} |")
    return "\n".join(lines)


def _winner(fp16_val, bf16_val):
    """Return the label of the lower value."""
    if fp16_val <= bf16_val:
        return "FP16"
    return "BF16"


def generate_report(fp16_timings, bf16_timings, sysinfo, output_path):
    """Write the full Markdown report to *output_path*."""
    parts = []

    # 1. Title
    parts.append("# Cosmos 2.5 Predict 14B — MI300X Benchmark Results\n")

    # 2. System Information
    parts.append("## System Information\n")
    parts.append("| Field | Value |")
    parts.append("|---|---|")
    parts.append(f"| GPU | {sysinfo.get('gpu', 'N/A')} |")
    parts.append(f"| GPU Memory | {sysinfo.get('gpu_memory', 'N/A')} |")
    parts.append(f"| ROCm Version | {sysinfo.get('rocm_version', 'N/A')} |")
    parts.append(f"| PyTorch Version | {sysinfo.get('pytorch_version', 'N/A')} |")
    parts.append(f"| Driver Version | {sysinfo.get('driver_version', 'N/A')} |\n")

    # 3. Timing Results
    parts.append("## Timing Results\n")
    parts.append("### FP16\n")
    parts.append(_timing_table(fp16_timings))
    parts.append("")
    parts.append("### BF16\n")
    parts.append(_timing_table(bf16_timings))
    parts.append("")

    # 4. Comparison
    fp16_total_w, _ = _total(fp16_timings)
    bf16_total_w, _ = _total(bf16_timings)
    fp16_denoise_w = fp16_timings["denoising"]["wall_s"]
    bf16_denoise_w = bf16_timings["denoising"]["wall_s"]

    parts.append("## Comparison\n")
    parts.append("| Metric | FP16 | BF16 | Winner |")
    parts.append("|---|---|---|---|")
    parts.append(
        f"| Total Wall Time (s) | {_fmt(fp16_total_w)} | {_fmt(bf16_total_w)} "
        f"| {_winner(fp16_total_w, bf16_total_w)} |"
    )
    parts.append(
        f"| Denoising Wall Time (s) | {_fmt(fp16_denoise_w)} | {_fmt(bf16_denoise_w)} "
        f"| {_winner(fp16_denoise_w, bf16_denoise_w)} |"
    )
    parts.append("")

    # 5. Recommendation
    parts.append("## Recommendation\n")
    faster = _winner(fp16_total_w, bf16_total_w)
    max_total = max(fp16_total_w, bf16_total_w)
    if max_total > 0:
        pct = abs(fp16_total_w - bf16_total_w) / max_total * 100
    else:
        pct = 0.0
    parts.append(
        f"{faster} is faster overall by {pct:.1f}%.\n"
    )

    # 6. Output Videos
    parts.append("## Output Videos\n")
    parts.append("- `cosmos_output_fp16.mp4`")
    parts.append("- `cosmos_output_bf16.mp4`\n")

    # 7. Notes
    parts.append("## Notes\n")
    parts.append("- Transformer Engine replaced with pure PyTorch")
    parts.append("- Flash Attention adaptation")
    parts.append("- ROCm compatibility shim\n")

    report = "\n".join(parts)

    with open(output_path, "w") as fh:
        fh.write(report)

    print(f"Report written to {output_path}")


def main():
    parser = argparse.ArgumentParser(
        description="Generate Cosmos benchmark report from FP16/BF16 timing logs."
    )
    parser.add_argument("--fp16-log", required=True, help="Path to FP16 timing log file.")
    parser.add_argument("--bf16-log", required=True, help="Path to BF16 timing log file.")
    parser.add_argument(
        "--output",
        default="cosmos_benchmark_results.md",
        help="Output report path (default: cosmos_benchmark_results.md).",
    )
    args = parser.parse_args()

    fp16_timings, fp16_sysinfo = parse_log(args.fp16_log, "FP16")
    bf16_timings, bf16_sysinfo = parse_log(args.bf16_log, "BF16")

    # Prefer FP16 sysinfo, then BF16, then fallback
    sysinfo = fp16_sysinfo or bf16_sysinfo or _fallback_sysinfo()

    generate_report(fp16_timings, bf16_timings, sysinfo, args.output)


if __name__ == "__main__":
    main()
