#!/usr/bin/env python3
"""Generate a Markdown benchmark report from FP16 and BF16 Cosmos inference logs."""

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
    """Parse a single log file and return (timings_dict, sysinfo_dict)."""
    if not os.path.isfile(path):
        sys.exit("Error: {} log file does not exist: {}".format(label, path))
    try:
        with open(path, "r") as fh:
            lines = fh.readlines()
    except OSError as exc:
        sys.exit("Error: cannot read {} log file {}: {}".format(label, path, exc))

    timings = {}
    sysinfo = None

    for line in lines:
        line = line.rstrip("\n")
        if line.startswith("TIMING_JSON: "):
            payload = line[len("TIMING_JSON: "):]
            obj = json.loads(payload)
            section = obj["section"]
            timings[section] = {
                "wall_s": float(obj["wall_s"]),
                "gpu_ms": float(obj["gpu_ms"]),
            }
        elif line.startswith("SYSINFO_JSON: "):
            payload = line[len("SYSINFO_JSON: "):]
            sysinfo = json.loads(payload)

    if len(timings) == 0:
        sys.exit("Error: no TIMING_JSON lines found in {} log file: {}".format(label, path))

    # Warn about missing sections and fill with zeros
    for sec in REQUIRED_SECTIONS:
        if sec not in timings:
            print(
                "Warning: section '{}' missing from {} log; using 0.0".format(sec, label),
                file=sys.stderr,
            )
            timings[sec] = {"wall_s": 0.0, "gpu_ms": 0.0}

    if sysinfo is None:
        sysinfo = _fallback_sysinfo()

    return timings, sysinfo


def _fallback_sysinfo():
    """Try to gather system info via torch; fall back to N/A."""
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
            info["gpu_memory"] = "{:.1f} GB".format(mem_bytes / (1024 ** 3))
        info["pytorch_version"] = torch.__version__
        hip = getattr(torch.version, "hip", None)
        if hip:
            info["rocm_version"] = hip
    except Exception:
        pass
    return info


def _timing_table(timings):
    """Return a Markdown table string for a single precision's timings."""
    lines = []
    lines.append("| Phase | Wall Time (s) | GPU Time (ms) |")
    lines.append("|-------|---------------|---------------|")
    total_wall = 0.0
    total_gpu = 0.0
    for sec in REQUIRED_SECTIONS:
        t = timings[sec]
        total_wall += t["wall_s"]
        total_gpu += t["gpu_ms"]
        lines.append(
            "| {} | {:.2f} | {:.2f} |".format(SECTION_LABELS[sec], t["wall_s"], t["gpu_ms"])
        )
    lines.append("| **Total** | **{:.2f}** | **{:.2f}** |".format(total_wall, total_gpu))
    return "\n".join(lines), total_wall, total_gpu


def _total_wall(timings):
    return sum(timings[s]["wall_s"] for s in REQUIRED_SECTIONS)


def generate_report(fp16_timings, bf16_timings, sysinfo, output_path):
    """Compose the full Markdown report and write it to output_path."""
    parts = []

    # 1. Title
    parts.append("# Cosmos 2.5 Predict 14B — MI300X Benchmark Results")
    parts.append("")

    # 2. System Information
    parts.append("## System Information")
    parts.append("")
    parts.append("| Field | Value |")
    parts.append("|-------|-------|")
    parts.append("| GPU | {} |".format(sysinfo.get("gpu", "N/A")))
    parts.append("| GPU Memory | {} |".format(sysinfo.get("gpu_memory", "N/A")))
    parts.append("| ROCm Version | {} |".format(sysinfo.get("rocm_version", "N/A")))
    parts.append("| PyTorch Version | {} |".format(sysinfo.get("pytorch_version", "N/A")))
    parts.append("| Driver Version | {} |".format(sysinfo.get("driver_version", "N/A")))
    parts.append("")

    # 3. Timing Results
    parts.append("## Timing Results")
    parts.append("")

    parts.append("### FP16")
    parts.append("")
    fp16_table, fp16_total_wall, _ = _timing_table(fp16_timings)
    parts.append(fp16_table)
    parts.append("")

    parts.append("### BF16")
    parts.append("")
    bf16_table, bf16_total_wall, _ = _timing_table(bf16_timings)
    parts.append(bf16_table)
    parts.append("")

    # 4. Comparison
    fp16_denoise = fp16_timings["denoising"]["wall_s"]
    bf16_denoise = bf16_timings["denoising"]["wall_s"]

    def winner(a, b):
        if a < b:
            return "FP16"
        elif b < a:
            return "BF16"
        return "Tie"

    parts.append("## Comparison")
    parts.append("")
    parts.append("| Metric | FP16 | BF16 | Winner |")
    parts.append("|--------|------|------|--------|")
    parts.append(
        "| Total Wall Time (s) | {:.2f} | {:.2f} | {} |".format(
            fp16_total_wall, bf16_total_wall, winner(fp16_total_wall, bf16_total_wall)
        )
    )
    parts.append(
        "| Denoising Wall Time (s) | {:.2f} | {:.2f} | {} |".format(
            fp16_denoise, bf16_denoise, winner(fp16_denoise, bf16_denoise)
        )
    )
    parts.append("")

    # 5. Recommendation
    overall_winner = winner(fp16_total_wall, bf16_total_wall)
    max_val = max(fp16_total_wall, bf16_total_wall)
    if max_val > 0:
        pct = abs(fp16_total_wall - bf16_total_wall) / max_val * 100
    else:
        pct = 0.0

    parts.append("## Recommendation")
    parts.append("")
    if overall_winner == "Tie":
        parts.append(
            "FP16 and BF16 show identical total wall time; neither is faster."
        )
    else:
        parts.append(
            "{} is faster overall by {:.1f}%.".format(overall_winner, pct)
        )
    parts.append("")

    # 6. Output Videos
    parts.append("## Output Videos")
    parts.append("")
    parts.append("- cosmos_output_fp16.mp4")
    parts.append("- cosmos_output_bf16.mp4")
    parts.append("")

    # 7. Notes
    parts.append("## Notes")
    parts.append("")
    parts.append("- Transformer Engine replaced with pure PyTorch")
    parts.append("- Flash Attention adaptation")
    parts.append("- ROCm compatibility shim")
    parts.append("")

    report = "\n".join(parts)

    with open(output_path, "w") as fh:
        fh.write(report)

    print("Report written to {}".format(output_path))


def main():
    parser = argparse.ArgumentParser(
        description="Generate Cosmos benchmark report from FP16 and BF16 timing logs."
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

    # Prefer sysinfo from fp16 log; fall back to bf16
    sysinfo = fp16_sysinfo if fp16_sysinfo else bf16_sysinfo

    generate_report(fp16_timings, bf16_timings, sysinfo, args.output)


if __name__ == "__main__":
    main()
