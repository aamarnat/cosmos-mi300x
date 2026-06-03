#!/usr/bin/env python3
"""
generate_report.py
------------------
Generates cosmos_benchmark_results.md from timing JSON files produced by
the Cosmos3-Nano inference scripts.

Usage:
    python generate_report.py \
        --bf16-timing outputs/timing_bf16.json \
        --fp16-timing outputs/timing_fp16.json \
        --output cosmos_benchmark_results.md
"""

import argparse
import json
import statistics
from datetime import datetime, timezone
from pathlib import Path

# ---------------------------------------------------------------------------
# Validation sentinel
# ---------------------------------------------------------------------------
REQUIRED_SECTIONS = [
    "## System Information",
    "## Inference Configuration",
    "## Timing Results",
    "## Overall Winner",
    "## Denoising Step Breakdown",
    "## ROCm Compatibility Notes",
    "## Generated Video",
    "## Reproduction Instructions",
]


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def fmt(value, precision_str=".2f"):
    """Return a formatted string or 'N/A' when value is None."""
    if value is None:
        return "N/A"
    return format(value, precision_str)


def compute_winner(bf16_val, fp16_val):
    """
    Return (winner_label, delta) tuple.
    winner_label is 'BF16 ✓', 'FP16 ✓', or 'N/A'.
    delta is absolute difference (float) or None.
    """
    if bf16_val is None or fp16_val is None:
        return "N/A", None
    delta = abs(bf16_val - fp16_val)
    winner = "BF16 ✓" if bf16_val <= fp16_val else "FP16 ✓"
    return winner, delta


def load_timing(path: str, label: str):
    """
    Load a timing JSON file.  Returns the parsed dict on success, or None
    if the file is missing / unreadable / malformed.  Prints a warning so
    the caller can attach a note to the report.
    """
    p = Path(path)
    if not p.exists():
        print(f"[WARNING] {label} timing file not found: {path}")
        return None
    try:
        with p.open("r", encoding="utf-8") as fh:
            data = json.load(fh)
        return data
    except (json.JSONDecodeError, OSError) as exc:
        print(f"[WARNING] Could not read {label} timing file ({path}): {exc}")
        return None


# ---------------------------------------------------------------------------
# Section builders
# ---------------------------------------------------------------------------

def build_section1_header() -> str:
    ts = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    return (
        "# Cosmos3-Nano Benchmark Results on AMD Instinct MI300X\n"
        f"Generated: {ts}"
    )


def build_section2_sysinfo() -> str:
    try:
        from sysinfo import collect as get_sysinfo  # type: ignore
        info = get_sysinfo()
    except ImportError:
        NA = "N/A (sysinfo module unavailable)"
        info = {
            "GPU": NA,
            "VRAM": NA,
            "ROCm Version": NA,
            "PyTorch Version": NA,
            "Driver Version": NA,
            "OS": NA,
            "Python Version": NA,
        }

    rows = [
        ("GPU",             info.get("GPU",             "N/A")),
        ("VRAM",            info.get("VRAM",            "N/A")),
        ("ROCm Version",    info.get("ROCm Version",    "N/A")),
        ("PyTorch Version", info.get("PyTorch Version", "N/A")),
        ("Driver Version",  info.get("Driver Version",  "N/A")),
        ("OS",              info.get("OS",              "N/A")),
        ("Python Version",  info.get("Python Version",  "N/A")),
    ]

    lines = [
        "## System Information",
        "",
        "| Field | Value |",
        "|---|---|",
    ]
    for field, value in rows:
        lines.append(f"| {field} | {value} |")
    return "\n".join(lines)


def build_section3_config() -> str:
    rows = [
        ("Model",           "nvidia/Cosmos3-Nano (16B MoT)"),
        ("Task",            "Image-to-Video"),
        ("Input",           "assets/ball_on_table.png (1280×720)"),
        ("Output Frames",   "24"),
        ("Frame Rate",      "5 FPS (dt=0.2)"),
        ("Duration",        "4.8 seconds"),
        ("Inference Steps", "35"),
        ("Guidance Scale",  "6.0"),
        ("Flow Shift",      "10.0"),
        ("GPU",             "AMD Instinct MI300X (single GPU)"),
        ("Random Seed",     "42"),
    ]

    lines = [
        "## Inference Configuration",
        "",
        "| Parameter | Value |",
        "|---|---|",
    ]
    for param, value in rows:
        lines.append(f"| {param} | {value} |")
    return "\n".join(lines)


def build_section4_timing(bf16: dict | None, fp16: dict | None) -> str:
    phases = [
        ("model_load_wall_s",  "Model Loading"),
        ("preprocessing_s",    "Preprocessing"),
        ("denoising_total_s",  "Denoising (total)"),
        ("postprocessing_s",   "Postprocessing"),
        ("total_s",            "**End-to-End Total**"),
    ]

    lines = [
        "## Timing Results",
        "",
        "| Phase | BF16 (s) | FP16 (s) | Delta (s) | Winner |",
        "|---|---|---|---|---|",
    ]

    for key, label in phases:
        bf16_val = bf16.get(key) if bf16 is not None else None
        fp16_val = fp16.get(key) if fp16 is not None else None
        winner, delta = compute_winner(bf16_val, fp16_val)
        delta_str = fmt(delta) if delta is not None else "N/A"
        lines.append(
            f"| {label} | {fmt(bf16_val)} | {fmt(fp16_val)} | {delta_str} | {winner} |"
        )

    notes = []
    if bf16 is None:
        notes.append("> ⚠️ BF16 timing data unavailable — file not found or unreadable.")
    if fp16 is None:
        notes.append("> ⚠️ FP16 timing data unavailable — file not found or unreadable.")
    if notes:
        lines.append("")
        lines.extend(notes)

    return "\n".join(lines)


def build_section5_winner(bf16: dict | None, fp16: dict | None) -> str:
    lines = ["## Overall Winner", ""]

    bf16_total = bf16.get("total_s") if bf16 is not None else None
    fp16_total = fp16.get("total_s") if fp16 is not None else None

    if bf16_total is None or fp16_total is None:
        lines.append(
            "> ⚠️ Comparison not possible — one or both timing files are unavailable."
        )
        if bf16_total is not None:
            lines.append(f"- BF16 end-to-end total: **{fmt(bf16_total)} s**")
        if fp16_total is not None:
            lines.append(f"- FP16 end-to-end total: **{fmt(fp16_total)} s**")
    else:
        winner, delta = compute_winner(bf16_total, fp16_total)
        pct = (delta / max(bf16_total, fp16_total)) * 100.0
        lines.append(f"**Winner: {winner}**")
        lines.append("")
        lines.append(f"| Metric | Value |")
        lines.append(f"|---|---|")
        lines.append(f"| BF16 end-to-end total | {fmt(bf16_total)} s |")
        lines.append(f"| FP16 end-to-end total | {fmt(fp16_total)} s |")
        lines.append(f"| Absolute difference   | {fmt(delta)} s |")
        lines.append(f"| Relative difference   | {fmt(pct)} % |")
        lines.append("")
        lines.append(
            "> 📝 The MI300X natively accelerates BF16 matrix-core operations, "
            "making BF16 the recommended precision for production workloads on this GPU."
        )

    return "\n".join(lines)


def build_section6_denoising(bf16: dict | None, fp16: dict | None) -> str:
    lines = ["## Denoising Step Breakdown", ""]

    # Prefer BF16, fall back to FP16
    source_label = None
    step_times = None
    if bf16 is not None and bf16.get("step_times"):
        step_times = bf16["step_times"]
        source_label = "BF16"
    elif fp16 is not None and fp16.get("step_times"):
        step_times = fp16["step_times"]
        source_label = "FP16"

    if not step_times:
        lines.append("> ⚠️ Denoising step-times data unavailable from both timing files.")
        return "\n".join(lines)

    lines.append(f"*Step times sourced from {source_label} run.*")
    lines.append("")

    n = len(step_times)
    t_min  = min(step_times)
    t_max  = max(step_times)
    t_mean = statistics.mean(step_times)
    t_std  = statistics.stdev(step_times) if n > 1 else 0.0

    lines += [
        "### Summary",
        "",
        "| Metric | Value |",
        "|---|---|",
        f"| Total steps | {n} |",
        f"| Min step time | {fmt(t_min, '.3f')} s |",
        f"| Max step time | {fmt(t_max, '.3f')} s |",
        f"| Mean step time | {fmt(t_mean, '.3f')} s |",
        f"| Std dev | {fmt(t_std, '.3f')} s |",
        "",
        "### Per-Step Times",
        "",
        "| Step | Time (s) |",
        "|---|---|",
    ]
    for i, t in enumerate(step_times, start=1):
        lines.append(f"| {i} | {fmt(t, '.3f')} |")

    return "\n".join(lines)


def build_section7_rocm() -> str:
    return """\
## ROCm Compatibility Notes

### Inference Path

Inference uses the Diffusers `Cosmos3OmniPipeline` running entirely on ROCm via \
PyTorch's HIP backend.  No CUDA-specific libraries are required at runtime.

### Patches Applied

The following source-level patches are applied automatically by `run_inference.py` \
before the pipeline is loaded:

1. **CUDA graph hint suppression** — prevents `torch.cuda.make_graphed_callables` \
errors by replacing CUDA-graph entry points with no-ops on HIP.
2. **Device map normalization** — rewrites any `"cuda"` device strings in the \
Diffusers device-map to the correct `"hip"` / `"rocm"` equivalents so all tensors \
land on the MI300X.
3. **SDPA backend enforcement** — forces `torch.backends.cuda.enable_flash_sdp(False)` \
and selects the memory-efficient attention backend compatible with ROCm SDPA kernels.

### Dependencies NOT Installed

The following packages are **not** required and must **not** be installed in the \
ROCm environment (they would cause import errors or CUDA-only crashes):

| Package | Reason omitted |
|---|---|
| `flash_attn` | CUDA-only; ROCm uses native SDPA |
| `transformer-engine` | CUDA-only FP8 path; not needed for BF16/FP16 |
| `apex` | CUDA-only fused kernels; not compatible with HIP |

### MI300X Environment Variables

| Variable | Value | Purpose |
|---|---|---|
| `HSA_OVERRIDE_GFX_VERSION` | `9.4.2` | Force gfx942 (MI300X) ISA selection |
| `PYTORCH_HIP_ALLOC_CONF` | `max_split_size_mb:512` | Reduce allocator fragmentation |
| `HIP_VISIBLE_DEVICES` | `0` | Pin to first GPU |
| `ROCR_VISIBLE_DEVICES` | `0` | ROCm runtime GPU visibility |"""


def build_section8_video(bf16: dict | None, fp16: dict | None) -> str:
    bf16_path = (
        bf16.get("video_path", "outputs/cosmos3_output_bf16.mp4")
        if bf16 is not None
        else "outputs/cosmos3_output_bf16.mp4"
    )
    fp16_path = (
        fp16.get("video_path", "outputs/cosmos3_output_fp16.mp4")
        if fp16 is not None
        else "outputs/cosmos3_output_fp16.mp4"
    )

    lines = [
        "## Generated Video",
        "",
        "| Property | BF16 | FP16 |",
        "|---|---|---|",
        f"| Output path | `{bf16_path}` | `{fp16_path}` |",
        "| Frame count | 24 | 24 |",
        "| Resolution | 1280×720 (720p) | 1280×720 (720p) |",
        "| Duration | 4.8 s | 4.8 s |",
        "| FPS | 5 | 5 |",
        "| Per-frame PNGs | `outputs/frames_bf16/` | `outputs/frames_fp16/` |",
    ]
    return "\n".join(lines)


def build_section9_repro() -> str:
    return """\
## Reproduction Instructions

```bash
# 1. Create and activate the ROCm-compatible Python environment
conda create -n cosmos_rocm python=3.10 -y
conda activate cosmos_rocm

# 2. Install ROCm-enabled PyTorch (adjust rocm version as needed)
pip install torch torchvision --index-url https://download.pytorch.org/whl/rocm6.0

# 3. Install Diffusers and remaining dependencies
pip install diffusers transformers accelerate imageio imageio-ffmpeg

# 4. Set MI300X environment variables
export HSA_OVERRIDE_GFX_VERSION=9.4.2
export PYTORCH_HIP_ALLOC_CONF=max_split_size_mb:512
export HIP_VISIBLE_DEVICES=0
export ROCR_VISIBLE_DEVICES=0

# 5. Run BF16 inference (outputs timing to outputs/timing_bf16.json)
python run_inference.py --precision bf16

# 6. Run FP16 inference (outputs timing to outputs/timing_fp16.json)
python run_inference.py --precision fp16

# 7. Generate this report
python generate_report.py \\
    --bf16-timing outputs/timing_bf16.json \\
    --fp16-timing outputs/timing_fp16.json \\
    --output cosmos_benchmark_results.md
```"""


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def generate(bf16_timing_path: str, fp16_timing_path: str, output_path: str) -> None:
    # 1. Load timing data (graceful fallback to None)
    bf16 = load_timing(bf16_timing_path, "BF16")
    fp16 = load_timing(fp16_timing_path, "FP16")

    # 2. Build all sections
    sections = [
        build_section1_header(),
        build_section2_sysinfo(),
        build_section3_config(),
        build_section4_timing(bf16, fp16),
        build_section5_winner(bf16, fp16),
        build_section6_denoising(bf16, fp16),
        build_section7_rocm(),
        build_section8_video(bf16, fp16),
        build_section9_repro(),
    ]

    report = "\n\n".join(sections) + "\n"

    # 3. Write output
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(report, encoding="utf-8")
    print(f"[OK] Report written to: {out}")

    # 4. Validate
    content = out.read_text(encoding="utf-8")
    all_ok = True
    for header in REQUIRED_SECTIONS:
        if header in content:
            print(f"[OK] Section found: {header!r}")
        else:
            print(f"[FAIL] Missing section: {header!r}")
            all_ok = False

    if all_ok:
        print("[OK] All required sections present — validation passed.")
    else:
        raise AssertionError("One or more required sections are missing from the report.")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate cosmos_benchmark_results.md from timing JSON files.",
    )
    parser.add_argument(
        "--bf16-timing",
        default="outputs/timing_bf16.json",
        metavar="PATH",
        help="Path to BF16 timing JSON (default: outputs/timing_bf16.json)",
    )
    parser.add_argument(
        "--fp16-timing",
        default="outputs/timing_fp16.json",
        metavar="PATH",
        help="Path to FP16 timing JSON (default: outputs/timing_fp16.json)",
    )
    parser.add_argument(
        "--output",
        default="cosmos_benchmark_results.md",
        metavar="PATH",
        help="Output Markdown file (default: cosmos_benchmark_results.md)",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    generate(
        bf16_timing_path=args.bf16_timing,
        fp16_timing_path=args.fp16_timing,
        output_path=args.output,
    )
