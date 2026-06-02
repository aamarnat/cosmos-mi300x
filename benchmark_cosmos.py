#!/usr/bin/env python3
"""
benchmark_cosmos.py

End-to-end benchmark for nvidia/Cosmos-Predict2.5-14B using the diffusers
Cosmos2_5_PredictBasePipeline.  Runs inference in both BF16 and FP16, records
per-step denoising times, VRAM usage, and pipeline load time, then writes a
JSON results file and a Markdown report.

The monkeypatch block below MUST remain the very first executable code so that
the Cosmos safety checker is neutralised before any diffusers internals load.
"""

# ---------------------------------------------------------------------------
# MONKEYPATCH — must come before any other import
# ---------------------------------------------------------------------------
import sys, types

# Step 1: Create a fake cosmos_guardrail module
fake_module = types.ModuleType("cosmos_guardrail")

class NoOpSafetyChecker:
    def __init__(self, *args, **kwargs): pass
    def forward(self, *args, **kwargs): return args[0] if args else None
    def check_text_safety(self, *args, **kwargs): return True, []
    def check_video_safety(self, *args, **kwargs): return True, []

fake_module.CosmosSafetyChecker = NoOpSafetyChecker
sys.modules["cosmos_guardrail"] = fake_module

# Step 2: Also patch it into diffusers internals
import diffusers.pipelines.cosmos.cosmos_guardrail as _cg
_cg.CosmosSafetyChecker = NoOpSafetyChecker

# ---------------------------------------------------------------------------
# Standard imports (only after the monkeypatch block)
# ---------------------------------------------------------------------------
import json
import platform
import subprocess
import time
from pathlib import Path

import imageio
import numpy as np
import torch
from PIL import Image

from diffusers import Cosmos2_5_PredictBasePipeline

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
MODEL_ID              = "nvidia/Cosmos-Predict2.5-14B"
REVISION              = "diffusers/base/post-trained"
NUM_FRAMES            = 25
WIDTH, HEIGHT         = 1280, 704
NUM_INFERENCE_STEPS   = 35
OUTPUT_DIR            = Path("cosmos_outputs")

# ---------------------------------------------------------------------------
# Helper: system information
# ---------------------------------------------------------------------------

def collect_system_info() -> dict:
    """Capture host and GPU environment details."""
    # ROCm version — prefer torch.version.hip, fall back to rocm-smi
    rocm_version = "N/A"
    hip_version = getattr(torch.version, "hip", None)
    if hip_version:
        rocm_version = hip_version
    else:
        try:
            result = subprocess.run(
                ["rocm-smi", "--version"],
                capture_output=True,
                text=True,
                timeout=10,
            )
            if result.returncode == 0:
                rocm_version = result.stdout.strip()
        except (FileNotFoundError, subprocess.TimeoutExpired):
            rocm_version = "N/A"

    # GPU properties
    gpu_name   = "N/A"
    total_vram = "N/A"
    if torch.cuda.is_available():
        gpu_name   = torch.cuda.get_device_name(0)
        props      = torch.cuda.get_device_properties(0)
        total_vram = round(props.total_memory / (1024 ** 3), 2)

    return {
        "platform":        platform.platform(),
        "python_version":  platform.python_version(),
        "torch_version":   torch.__version__,
        "rocm_version":    rocm_version,
        "cuda_available":  torch.cuda.is_available(),
        "gpu_name":        gpu_name,
        "total_vram_gb":   total_vram,
        "num_gpus":        torch.cuda.device_count(),
    }


# ---------------------------------------------------------------------------
# Helper: current VRAM usage
# ---------------------------------------------------------------------------

def get_vram_usage() -> dict:
    """Return currently allocated and peak VRAM on device 0 in GB."""
    allocated_bytes = torch.cuda.memory_allocated(0)
    peak_bytes      = torch.cuda.max_memory_allocated(0)
    return {
        "allocated_gb": round(allocated_bytes / (1024 ** 3), 3),
        "peak_gb":      round(peak_bytes      / (1024 ** 3), 3),
    }


# ---------------------------------------------------------------------------
# Core benchmark runner
# ---------------------------------------------------------------------------

def run_benchmark(
    dtype:      torch.dtype,
    dtype_name: str,
    input_image: Image.Image,
    prompt:     str,
) -> dict:
    """
    Load the pipeline, run a single inference, record timings, save outputs.

    Parameters
    ----------
    dtype      : torch dtype to use (torch.bfloat16 or torch.float16)
    dtype_name : human-readable label, e.g. "BF16" or "FP16"
    input_image: PIL RGB image used as conditioning frame
    prompt     : text prompt for the generation

    Returns
    -------
    dict with benchmark metrics
    """
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------
    # 1. Load pipeline
    # ------------------------------------------------------------------
    print(f"\n{'='*60}")
    print(f"[{dtype_name}] Loading pipeline …")
    print(f"{'='*60}")

    t_load_start = time.time()
    pipe = Cosmos2_5_PredictBasePipeline.from_pretrained(
        MODEL_ID,
        revision=REVISION,
        torch_dtype=dtype,
    )
    pipe.to("cuda")
    # pipe.enable_model_cpu_offload()  # uncomment to trade speed for VRAM
    pipeline_load_time = time.time() - t_load_start

    print(f"[{dtype_name}] Pipeline loaded in {pipeline_load_time:.2f}s")

    # ------------------------------------------------------------------
    # 2. Per-step callback
    # ------------------------------------------------------------------
    step_times:    list[float] = []
    _step_wall_t0: list[float] = [None]   # mutable container to hold ref time

    def step_callback(pipeline, step_index, timestep, callback_kwargs):
        """Record wall time of each completed denoising step."""
        torch.cuda.synchronize()
        now = time.time()
        if _step_wall_t0[0] is not None:
            step_times.append(now - _step_wall_t0[0])
        _step_wall_t0[0] = now
        return callback_kwargs

    # ------------------------------------------------------------------
    # 3. Run inference
    # ------------------------------------------------------------------
    print(f"[{dtype_name}] Starting inference ({NUM_INFERENCE_STEPS} steps) …")
    torch.cuda.reset_peak_memory_stats(0)

    # Seed the wall-clock reference just before inference starts
    torch.cuda.synchronize()
    _step_wall_t0[0] = time.time()
    t0 = _step_wall_t0[0]

    output = pipe(
        image=input_image,
        prompt=prompt,
        num_frames=NUM_FRAMES,
        width=WIDTH,
        height=HEIGHT,
        num_inference_steps=NUM_INFERENCE_STEPS,
        callback_on_step_end=step_callback,
        generator=torch.Generator("cuda").manual_seed(42),
    )

    torch.cuda.synchronize()
    total_inference_time = time.time() - t0

    # VRAM after inference
    vram_info    = get_vram_usage()
    peak_vram_gb = vram_info["peak_gb"]

    print(f"[{dtype_name}] Inference complete in {total_inference_time:.2f}s")
    print(f"[{dtype_name}] Peak VRAM: {peak_vram_gb:.2f} GB")

    # ------------------------------------------------------------------
    # 4. Extract frames
    # ------------------------------------------------------------------
    # diffusers Cosmos pipeline returns an object whose .frames attribute
    # is a list-of-lists: [[PIL.Image, ...]] — one list per batch item.
    raw_frames = output.frames
    if isinstance(raw_frames[0], list):
        frames: list[Image.Image] = raw_frames[0]
    else:
        frames = list(raw_frames)

    print(f"[{dtype_name}] Extracted {len(frames)} frames")

    # ------------------------------------------------------------------
    # 5. Save videos and still images
    # ------------------------------------------------------------------
    def _save_video(path: Path, fps: int) -> None:
        with imageio.get_writer(
            str(path),
            format="FFMPEG",
            mode="I",
            fps=fps,
            codec="libx264",
            pixelformat="yuv420p",
        ) as writer:
            for frame in frames:
                writer.append_data(np.array(frame))
        print(f"[{dtype_name}] Saved {path} ({fps} fps)")

    video_5fps_path  = OUTPUT_DIR / f"{dtype_name}_cosmos_5fps.mp4"
    video_16fps_path = OUTPUT_DIR / f"{dtype_name}_cosmos_16fps.mp4"
    first_frame_path = OUTPUT_DIR / f"{dtype_name}_first_frame.png"
    last_frame_path  = OUTPUT_DIR / f"{dtype_name}_last_frame.png"

    _save_video(video_5fps_path,  fps=5)
    _save_video(video_16fps_path, fps=16)

    frames[0].save(str(first_frame_path))
    frames[-1].save(str(last_frame_path))
    print(f"[{dtype_name}] Saved first/last frames")

    # ------------------------------------------------------------------
    # 6. Compute step-time statistics
    # ------------------------------------------------------------------
    num_steps = len(step_times)
    if num_steps > 0:
        mean_step_time  = float(np.mean(step_times))
        min_step_time   = float(np.min(step_times))
        max_step_time   = float(np.max(step_times))
        first_step_time = step_times[0]
    else:
        mean_step_time = min_step_time = max_step_time = first_step_time = 0.0

    # Clean up the pipeline to free VRAM before the next run
    del pipe
    torch.cuda.empty_cache()

    return {
        "dtype_name":           dtype_name,
        "pipeline_load_time":   round(pipeline_load_time,   3),
        "total_inference_time": round(total_inference_time, 3),
        "step_times":           [round(t, 4) for t in step_times],
        "num_steps":            num_steps,
        "peak_vram_gb":         round(peak_vram_gb,   3),
        "mean_step_time":       round(mean_step_time,  4),
        "min_step_time":        round(min_step_time,   4),
        "max_step_time":        round(max_step_time,   4),
        "first_step_time":      round(first_step_time, 4),
    }


# ---------------------------------------------------------------------------
# Markdown report writer
# ---------------------------------------------------------------------------

def write_markdown_report(
    sys_info:     dict,
    results_bf16: dict,
    results_fp16: dict,
    output_files: list[dict],
) -> None:
    """Write a detailed Markdown benchmark report."""

    report_path = Path("cosmos_benchmark_results.md")

    def _fmt(value, unit="", decimals=3) -> str:
        if isinstance(value, float):
            return f"{value:.{decimals}f}{unit}"
        return f"{value}{unit}"

    lines: list[str] = []
    a = lines.append   # shorthand

    # ------------------------------------------------------------------
    # Title
    # ------------------------------------------------------------------
    a("# Cosmos-Predict2.5-14B Benchmark Results")
    a("")
    a(f"*Generated on: {time.strftime('%Y-%m-%d %H:%M:%S')}*")
    a("")

    # ------------------------------------------------------------------
    # System Information
    # ------------------------------------------------------------------
    a("## System Information")
    a("")
    a("| Property | Value |")
    a("|----------|-------|")
    a(f"| Platform       | `{sys_info['platform']}` |")
    a(f"| Python Version | `{sys_info['python_version']}` |")
    a(f"| PyTorch Version| `{sys_info['torch_version']}` |")
    a(f"| ROCm Version   | `{sys_info['rocm_version']}` |")
    a(f"| CUDA Available | `{sys_info['cuda_available']}` |")
    a(f"| GPU Name       | `{sys_info['gpu_name']}` |")
    a(f"| Total VRAM     | `{sys_info['total_vram_gb']} GB` |")
    a(f"| GPU Count      | `{sys_info['num_gpus']}` |")
    a("")

    # ------------------------------------------------------------------
    # Inference Configuration
    # ------------------------------------------------------------------
    a("## Inference Configuration")
    a("")
    a("| Parameter | Value |")
    a("|-----------|-------|")
    a(f"| Model ID             | `{MODEL_ID}` |")
    a(f"| Revision             | `{REVISION}` |")
    a(f"| Number of Frames     | `{NUM_FRAMES}` |")
    a(f"| Resolution           | `{WIDTH} × {HEIGHT}` |")
    a(f"| Inference Steps      | `{NUM_INFERENCE_STEPS}` |")
    a(f"| Random Seed          | `42` |")
    a("")

    # ------------------------------------------------------------------
    # Helper: single-precision results table
    # ------------------------------------------------------------------
    def _results_table(r: dict) -> None:
        a(f"### Results: {r['dtype_name']}")
        a("")
        a("| Metric | Value |")
        a("|--------|-------|")
        a(f"| Pipeline Load Time   | `{r['pipeline_load_time']:.3f} s` |")
        a(f"| Total Inference Time | `{r['total_inference_time']:.3f} s` |")
        a(f"| Mean Step Time       | `{r['mean_step_time']:.4f} s` |")
        a(f"| First Step Time      | `{r['first_step_time']:.4f} s` |")
        a(f"| Min Step Time        | `{r['min_step_time']:.4f} s` |")
        a(f"| Max Step Time        | `{r['max_step_time']:.4f} s` |")
        a(f"| Peak VRAM            | `{r['peak_vram_gb']:.3f} GB` |")
        a("")

    _results_table(results_bf16)
    _results_table(results_fp16)

    # ------------------------------------------------------------------
    # Per-step denoising times
    # ------------------------------------------------------------------
    def _step_table(r: dict) -> None:
        a(f"### Per-Step Denoising Times — {r['dtype_name']}")
        a("")
        a("| Step | Time (s) |")
        a("|------|----------|")
        for i, t in enumerate(r["step_times"], start=1):
            a(f"| {i:>4} | `{t:.4f}` |")
        a("")

    _step_table(results_bf16)
    _step_table(results_fp16)

    # ------------------------------------------------------------------
    # Precision comparison table
    # ------------------------------------------------------------------
    a("## Precision Comparison")
    a("")
    a("| Metric | BF16 | FP16 | Difference (BF16 − FP16) |")
    a("|--------|------|------|--------------------------|")

    metrics = [
        ("Pipeline Load Time (s)",   "pipeline_load_time",   ".3f"),
        ("Total Inference Time (s)",  "total_inference_time", ".3f"),
        ("Mean Step Time (s)",        "mean_step_time",       ".4f"),
        ("First Step Time (s)",       "first_step_time",      ".4f"),
        ("Min Step Time (s)",         "min_step_time",        ".4f"),
        ("Max Step Time (s)",         "max_step_time",        ".4f"),
        ("Peak VRAM (GB)",            "peak_vram_gb",         ".3f"),
    ]

    for label, key, fmt in metrics:
        v_bf16 = results_bf16[key]
        v_fp16 = results_fp16[key]
        diff   = v_bf16 - v_fp16
        sign   = "+" if diff >= 0 else ""
        a(
            f"| {label} "
            f"| `{v_bf16:{fmt[1:]}}` "
            f"| `{v_fp16:{fmt[1:]}}` "
            f"| `{sign}{diff:{fmt[1:]}}` |"
        )

    a("")

    # ------------------------------------------------------------------
    # Output files
    # ------------------------------------------------------------------
    a("## Output Files")
    a("")
    a("| File | Size |")
    a("|------|------|")
    for f in output_files:
        a(f"| `{f['path']}` | {f['size_mb']:.2f} MB |")
    a("")

    # ------------------------------------------------------------------
    # Write to disk
    # ------------------------------------------------------------------
    report_path.write_text("\n".join(lines), encoding="utf-8")
    print(f"\nMarkdown report written to: {report_path}")


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------

def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------
    # Load (or generate) the input image
    # ------------------------------------------------------------------
    input_image_path = Path("input_image.png")
    if input_image_path.exists():
        input_image = Image.open(str(input_image_path)).convert("RGB")
        print(f"Loaded input image from {input_image_path}")
    else:
        print("input_image.png not found — generating it …")
        from generate_input_image import generate_image as _generate_input_image
        input_image = _generate_input_image()
        input_image.save(str(input_image_path))
        print(f"Generated and saved input image to {input_image_path}")

    prompt = "A red ball rolls slowly across the surface of a wooden table"

    # ------------------------------------------------------------------
    # BF16 benchmark
    # ------------------------------------------------------------------
    results_bf16 = run_benchmark(torch.bfloat16, "BF16", input_image, prompt)
    torch.cuda.empty_cache()

    # ------------------------------------------------------------------
    # FP16 benchmark
    # ------------------------------------------------------------------
    results_fp16 = run_benchmark(torch.float16, "FP16", input_image, prompt)
    torch.cuda.empty_cache()

    # ------------------------------------------------------------------
    # System information (collected after inference so GPU is confirmed up)
    # ------------------------------------------------------------------
    sys_info = collect_system_info()

    # ------------------------------------------------------------------
    # Build list of output files with sizes
    # ------------------------------------------------------------------
    candidate_paths = [
        OUTPUT_DIR / "BF16_cosmos_5fps.mp4",
        OUTPUT_DIR / "BF16_cosmos_16fps.mp4",
        OUTPUT_DIR / "BF16_first_frame.png",
        OUTPUT_DIR / "BF16_last_frame.png",
        OUTPUT_DIR / "FP16_cosmos_5fps.mp4",
        OUTPUT_DIR / "FP16_cosmos_16fps.mp4",
        OUTPUT_DIR / "FP16_first_frame.png",
        OUTPUT_DIR / "FP16_last_frame.png",
    ]

    output_files: list[dict] = []
    for p in candidate_paths:
        if p.exists():
            size_mb = p.stat().st_size / (1024 ** 2)
            output_files.append({"path": str(p), "size_mb": round(size_mb, 3)})

    # ------------------------------------------------------------------
    # Write JSON results
    # ------------------------------------------------------------------
    json_path = Path("cosmos_benchmark_results.json")
    payload = {
        "timestamp":    time.strftime("%Y-%m-%dT%H:%M:%S"),
        "sys_info":     sys_info,
        "config": {
            "model_id":            MODEL_ID,
            "revision":            REVISION,
            "num_frames":          NUM_FRAMES,
            "width":               WIDTH,
            "height":              HEIGHT,
            "num_inference_steps": NUM_INFERENCE_STEPS,
            "prompt":              prompt,
        },
        "results_bf16": results_bf16,
        "results_fp16": results_fp16,
        "output_files": output_files,
    }
    json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"JSON results written to: {json_path}")

    # ------------------------------------------------------------------
    # Write Markdown report
    # ------------------------------------------------------------------
    write_markdown_report(sys_info, results_bf16, results_fp16, output_files)

    # ------------------------------------------------------------------
    # Print summary to stdout
    # ------------------------------------------------------------------
    print("\n" + "=" * 60)
    print("BENCHMARK SUMMARY")
    print("=" * 60)
    print(f"{'Metric':<30} {'BF16':>12} {'FP16':>12}")
    print("-" * 56)
    print(
        f"{'Pipeline Load Time (s)':<30} "
        f"{results_bf16['pipeline_load_time']:>12.3f} "
        f"{results_fp16['pipeline_load_time']:>12.3f}"
    )
    print(
        f"{'Total Inference Time (s)':<30} "
        f"{results_bf16['total_inference_time']:>12.3f} "
        f"{results_fp16['total_inference_time']:>12.3f}"
    )
    print(
        f"{'Mean Step Time (s)':<30} "
        f"{results_bf16['mean_step_time']:>12.4f} "
        f"{results_fp16['mean_step_time']:>12.4f}"
    )
    print(
        f"{'Peak VRAM (GB)':<30} "
        f"{results_bf16['peak_vram_gb']:>12.3f} "
        f"{results_fp16['peak_vram_gb']:>12.3f}"
    )
    print("=" * 60)
    print(f"\nAll outputs saved under: {OUTPUT_DIR}/")
    print(f"JSON report : {json_path}")
    print(f"MD report   : cosmos_benchmark_results.md")


if __name__ == "__main__":
    main()
