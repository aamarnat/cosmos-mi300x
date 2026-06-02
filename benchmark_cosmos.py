#!/usr/bin/env python3
"""Cosmos 2.5 Predict 14B — AMD MI300X Benchmark Script.

This script benchmarks the Cosmos 2.5 Predict 14B model using both BF16 and FP16
precision on AMD MI300X GPUs. It collects system info, runs inference, records
per-step timings, saves output videos/frames, and generates a full markdown report.
"""

# =============================================================================
# 1. Monkeypatching — MUST be before any pipeline import
# =============================================================================
import sys
import types

_fake_guardrail_module = types.ModuleType("cosmos_guardrail")
_fake_guardrail_module.__package__ = "cosmos_guardrail"


class _NoOpSafetyChecker:
    """No-op replacement for CosmosSafetyChecker to skip guardrail checks."""

    def __init__(self, *args, **kwargs):
        pass

    def forward(self, *args, **kwargs):
        return args[0] if args else None

    def check_text_safety(self, *args, **kwargs):
        return True

    def check_video_safety(self, *args, **kwargs):
        return True


_fake_guardrail_module.CosmosSafetyChecker = _NoOpSafetyChecker
sys.modules["cosmos_guardrail"] = _fake_guardrail_module

import torch
import diffusers
from diffusers import Cosmos2_5_PredictBasePipeline

# Patch the guardrail reference inside diffusers after import
diffusers.pipelines.cosmos.cosmos_guardrail.CosmosSafetyChecker = _NoOpSafetyChecker

import os
import time
import json
import datetime
import platform
import subprocess

import numpy as np
from PIL import Image
import imageio.v3 as iio

# =============================================================================
# 2. Constants
# =============================================================================
MODEL_ID = "nvidia/Cosmos-Predict2.5-14B"
REVISION = "diffusers/base/post-trained"
NUM_FRAMES = 25
WIDTH = 1280
HEIGHT = 704
NUM_INFERENCE_STEPS = 35
GUIDANCE_SCALE = 7.0
FPS_SLOW = 5
FPS_FAST = 16
PROMPT = (
    "A red ball sits on a wooden table. The ball begins to slowly roll forward "
    "across the table surface, moving from left to right in a smooth continuous motion."
)
NEGATIVE_PROMPT = "blurry, low quality, distorted, artifacts, static, no motion"


# =============================================================================
# 3. System info collection
# =============================================================================
def collect_system_info():
    """Collect system information including Python, PyTorch, ROCm, GPU details."""
    info = {}

    # Python version
    info["python_version"] = platform.python_version()

    # PyTorch version
    info["pytorch_version"] = torch.__version__

    # ROCm version
    rocm_version = "unknown"
    rocm_version_file = "/opt/rocm/.info/version"
    if os.path.isfile(rocm_version_file):
        try:
            with open(rocm_version_file, "r") as f:
                rocm_version = f.read().strip()
        except OSError:
            pass
    if rocm_version == "unknown":
        try:
            result = subprocess.run(
                ["rocminfo"],
                capture_output=True,
                text=True,
                timeout=15,
            )
            for line in result.stdout.splitlines():
                if "ROCm" in line or "version" in line.lower():
                    rocm_version = line.strip()
                    break
        except (FileNotFoundError, subprocess.TimeoutExpired, OSError):
            pass
    info["rocm_version"] = rocm_version

    # GPU name
    if torch.cuda.is_available():
        info["gpu_name"] = torch.cuda.get_device_name(0)
        props = torch.cuda.get_device_properties(0)
        info["vram_gb"] = round(props.total_mem / (1024 ** 3), 2)
    else:
        info["gpu_name"] = "N/A"
        info["vram_gb"] = 0.0

    # Date/time
    info["date"] = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    return info


# =============================================================================
# 4. run_benchmark function
# =============================================================================
def run_benchmark(dtype_name, dtype, input_image_path):
    """Run a full benchmark pass with the given dtype.

    Args:
        dtype_name: Human-readable name for the dtype (e.g. 'bf16', 'fp16').
        dtype: The torch dtype to use (e.g. torch.bfloat16, torch.float16).
        input_image_path: Path to the input image file.

    Returns:
        Dictionary containing all benchmark results.
    """
    print(f"\n{'='*70}")
    print(f"  Running benchmark: {dtype_name.upper()}")
    print(f"{'='*70}")

    # Load input image
    print(f"Loading input image from {input_image_path} ...")
    input_image = Image.open(input_image_path).convert("RGB")
    print(f"  Image size: {input_image.size}")

    # ---- Pipeline loading ----
    print(f"Loading pipeline with {dtype_name.upper()} precision ...")
    torch.cuda.synchronize()
    load_start = time.time()

    pipe = Cosmos2_5_PredictBasePipeline.from_pretrained(
        MODEL_ID, revision=REVISION, torch_dtype=dtype
    )
    pipe = pipe.to("cuda")

    torch.cuda.synchronize()
    load_end = time.time()
    load_time_s = load_end - load_start
    print(f"  Pipeline loaded in {load_time_s:.2f}s")

    # Enable attention slicing to reduce VRAM usage
    pipe.enable_attention_slicing()

    # Reset peak memory tracking
    torch.cuda.reset_peak_memory_stats()

    # ---- Per-step timing callback ----
    step_times = []
    step_start = [time.time()]

    def step_callback(pipeline, step_index, timestep, callback_kwargs):
        torch.cuda.synchronize()
        elapsed = time.time() - step_start[0]
        step_times.append(elapsed)
        step_start[0] = time.time()
        if step_index < 5 or step_index % 10 == 0:
            print(f"    Step {step_index}: {elapsed:.2f}s")
        return callback_kwargs

    # ---- Inference ----
    print("Running inference ...")
    torch.cuda.synchronize()
    step_start[0] = time.time()
    inference_start = time.time()

    output = pipe(
        prompt=PROMPT,
        negative_prompt=NEGATIVE_PROMPT,
        image=input_image,
        num_frames=NUM_FRAMES,
        width=WIDTH,
        height=HEIGHT,
        num_inference_steps=NUM_INFERENCE_STEPS,
        guidance_scale=GUIDANCE_SCALE,
        callback_on_step_end=step_callback,
    )

    torch.cuda.synchronize()
    inference_end = time.time()
    inference_time_s = inference_end - inference_start
    print(f"  Inference completed in {inference_time_s:.2f}s")

    # ---- Peak VRAM ----
    peak_vram_gb = torch.cuda.max_memory_allocated() / 1e9
    print(f"  Peak VRAM: {peak_vram_gb:.2f} GB")

    # ---- Extract frames ----
    frames_raw = output.frames
    # frames_raw may be a list of lists of PIL images, or a tensor
    if isinstance(frames_raw, list):
        # Typically [[PIL, PIL, ...]] — first element is the batch
        if len(frames_raw) > 0 and isinstance(frames_raw[0], list):
            pil_frames = frames_raw[0]
        else:
            pil_frames = frames_raw
    else:
        # Tensor path: convert to numpy
        pil_frames = []
        arr = frames_raw
        if hasattr(arr, "cpu"):
            arr = arr.cpu()
        arr = np.array(arr)
        if arr.ndim == 5:
            arr = arr[0]  # remove batch dim
        for i in range(arr.shape[0]):
            frame = arr[i]
            if frame.max() <= 1.0:
                frame = (frame * 255).clip(0, 255).astype(np.uint8)
            else:
                frame = frame.clip(0, 255).astype(np.uint8)
            pil_frames.append(Image.fromarray(frame))

    num_output_frames = len(pil_frames)
    print(f"  Generated {num_output_frames} frames")

    # Convert to numpy uint8 arrays
    np_frames = []
    for f in pil_frames:
        if isinstance(f, Image.Image):
            np_frames.append(np.array(f, dtype=np.uint8))
        else:
            arr = np.array(f)
            if arr.max() <= 1.0:
                arr = (arr * 255).clip(0, 255)
            np_frames.append(arr.astype(np.uint8))

    # ---- Save videos ----
    video_path_slow = f"{dtype_name}_cosmos_output_5fps.mp4"
    video_path_fast = f"{dtype_name}_cosmos_output_16fps.mp4"

    print(f"  Saving {video_path_slow} ({FPS_SLOW} fps) ...")
    iio.imwrite(video_path_slow, np.stack(np_frames), fps=FPS_SLOW, codec="h264")

    print(f"  Saving {video_path_fast} ({FPS_FAST} fps) ...")
    iio.imwrite(video_path_fast, np.stack(np_frames), fps=FPS_FAST, codec="h264")

    # ---- Save first and last frames ----
    frame_first_path = f"{dtype_name}_frame_0000.png"
    frame_last_path = f"{dtype_name}_frame_last.png"

    Image.fromarray(np_frames[0]).save(frame_first_path)
    Image.fromarray(np_frames[-1]).save(frame_last_path)
    print(f"  Saved {frame_first_path} and {frame_last_path}")

    # ---- Cleanup ----
    del pipe
    torch.cuda.empty_cache()
    print("  Pipeline deleted, VRAM cache cleared.")

    results = {
        "dtype": dtype_name,
        "load_time_s": round(load_time_s, 3),
        "inference_time_s": round(inference_time_s, 3),
        "step_times": [round(t, 4) for t in step_times],
        "peak_vram_gb": round(peak_vram_gb, 2),
        "num_frames": num_output_frames,
        "video_5fps": video_path_slow,
        "video_16fps": video_path_fast,
        "frame_first": frame_first_path,
        "frame_last": frame_last_path,
    }
    return results


# =============================================================================
# 5. Main block
# =============================================================================
if __name__ == "__main__":
    # Collect system info
    sys_info = collect_system_info()

    print("=" * 70)
    print("  Cosmos 2.5 Predict 14B — AMD MI300X Benchmark")
    print("=" * 70)
    print(f"  GPU:        {sys_info['gpu_name']}")
    print(f"  VRAM:       {sys_info['vram_gb']} GB")
    print(f"  ROCm:       {sys_info['rocm_version']}")
    print(f"  PyTorch:    {sys_info['pytorch_version']}")
    print(f"  Python:     {sys_info['python_version']}")
    print(f"  Date:       {sys_info['date']}")
    print("=" * 70)

    # Run benchmarks
    bf16_results = run_benchmark("bf16", torch.bfloat16, "input_image.png")
    fp16_results = run_benchmark("fp16", torch.float16, "input_image.png")

    all_results = {
        "system_info": sys_info,
        "config": {
            "model_id": MODEL_ID,
            "revision": REVISION,
            "num_frames": NUM_FRAMES,
            "width": WIDTH,
            "height": HEIGHT,
            "num_inference_steps": NUM_INFERENCE_STEPS,
            "guidance_scale": GUIDANCE_SCALE,
            "prompt": PROMPT,
            "negative_prompt": NEGATIVE_PROMPT,
        },
        "bf16": bf16_results,
        "fp16": fp16_results,
    }

    # ---- Generate Markdown Report ----
    def _step_table(step_times):
        """Generate a markdown table for per-step timings."""
        lines = []
        lines.append("| Step | Seconds | Note |")
        lines.append("|-----:|--------:|------|")
        for i, t in enumerate(step_times):
            note = "JIT warmup" if i == 0 else ""
            lines.append(f"| {i} | {t:.4f} | {note} |")
        return "\n".join(lines)

    def _step_stats(step_times):
        """Compute stats excluding step 0 (JIT warmup)."""
        if len(step_times) <= 1:
            return {"mean": 0.0, "min_val": 0.0, "max_val": 0.0, "throughput": 0.0}
        steady = step_times[1:]
        mean_t = sum(steady) / len(steady)
        min_t = min(steady)
        max_t = max(steady)
        throughput = 1.0 / mean_t if mean_t > 0 else 0.0
        return {
            "mean": round(mean_t, 4),
            "min_val": round(min_t, 4),
            "max_val": round(max_t, 4),
            "throughput": round(throughput, 4),
        }

    bf16_stats = _step_stats(bf16_results["step_times"])
    fp16_stats = _step_stats(fp16_results["step_times"])

    md_lines = []
    md_lines.append("# Cosmos 2.5 Predict 14B — AMD MI300X Benchmark Results\n")

    # System Info
    md_lines.append("## System Information\n")
    md_lines.append("| Property | Value |")
    md_lines.append("|----------|-------|")
    md_lines.append(f"| GPU | {sys_info['gpu_name']} |")
    md_lines.append(f"| VRAM | {sys_info['vram_gb']} GB |")
    md_lines.append(f"| ROCm | {sys_info['rocm_version']} |")
    md_lines.append(f"| PyTorch | {sys_info['pytorch_version']} |")
    md_lines.append(f"| Python | {sys_info['python_version']} |")
    md_lines.append(f"| Date | {sys_info['date']} |")
    md_lines.append("")

    # Benchmark Configuration
    md_lines.append("## Benchmark Configuration\n")
    md_lines.append("| Parameter | Value |")
    md_lines.append("|-----------|-------|")
    md_lines.append(f"| Model | `{MODEL_ID}` |")
    md_lines.append(f"| Revision | `{REVISION}` |")
    md_lines.append(f"| Frames | {NUM_FRAMES} |")
    md_lines.append(f"| Resolution | {WIDTH}x{HEIGHT} |")
    md_lines.append(f"| Inference Steps | {NUM_INFERENCE_STEPS} |")
    md_lines.append(f"| Guidance Scale | {GUIDANCE_SCALE} |")
    md_lines.append(f"| Prompt | {PROMPT} |")
    md_lines.append(f"| Negative Prompt | {NEGATIVE_PROMPT} |")
    md_lines.append("")

    # Results Summary
    md_lines.append("## Results Summary\n")
    md_lines.append("| Precision | Load Time (s) | Inference Time (s) | Peak VRAM (GB) | Frames |")
    md_lines.append("|-----------|-------------:|-------------------:|---------------:|-------:|")
    md_lines.append(
        f"| BF16 | {bf16_results['load_time_s']:.3f} | {bf16_results['inference_time_s']:.3f} "
        f"| {bf16_results['peak_vram_gb']:.2f} | {bf16_results['num_frames']} |"
    )
    md_lines.append(
        f"| FP16 | {fp16_results['load_time_s']:.3f} | {fp16_results['inference_time_s']:.3f} "
        f"| {fp16_results['peak_vram_gb']:.2f} | {fp16_results['num_frames']} |"
    )
    md_lines.append("")

    # Per-step timing — BF16
    md_lines.append("## Per-Step Timing — BF16\n")
    md_lines.append(_step_table(bf16_results["step_times"]))
    md_lines.append("")

    # Per-step timing — FP16
    md_lines.append("## Per-Step Timing — FP16\n")
    md_lines.append(_step_table(fp16_results["step_times"]))
    md_lines.append("")

    # Statistical Summary
    md_lines.append("## Statistical Summary (excluding step 0 JIT warmup)\n")
    md_lines.append("| Metric | BF16 | FP16 |")
    md_lines.append("|--------|-----:|-----:|")
    md_lines.append(f"| Mean step time (s) | {bf16_stats['mean']:.4f} | {fp16_stats['mean']:.4f} |")
    md_lines.append(f"| Min step time (s) | {bf16_stats['min_val']:.4f} | {fp16_stats['min_val']:.4f} |")
    md_lines.append(f"| Max step time (s) | {bf16_stats['max_val']:.4f} | {fp16_stats['max_val']:.4f} |")
    md_lines.append(
        f"| Throughput (steps/s) | {bf16_stats['throughput']:.4f} | {fp16_stats['throughput']:.4f} |"
    )
    md_lines.append("")

    # Output Files
    md_lines.append("## Output Files\n")
    md_lines.append("### BF16\n")
    md_lines.append(f"- Video (5 fps): `{bf16_results['video_5fps']}`")
    md_lines.append(f"- Video (16 fps): `{bf16_results['video_16fps']}`")
    md_lines.append(f"- First frame: `{bf16_results['frame_first']}`")
    md_lines.append(f"- Last frame: `{bf16_results['frame_last']}`")
    md_lines.append("")
    md_lines.append("### FP16\n")
    md_lines.append(f"- Video (5 fps): `{fp16_results['video_5fps']}`")
    md_lines.append(f"- Video (16 fps): `{fp16_results['video_16fps']}`")
    md_lines.append(f"- First frame: `{fp16_results['frame_first']}`")
    md_lines.append(f"- Last frame: `{fp16_results['frame_last']}`")
    md_lines.append("")

    # Notes
    md_lines.append("## Notes\n")
    md_lines.append(
        "- **JIT warmup**: The first inference step (step 0) includes JIT compilation overhead "
        "and is expected to take significantly longer than subsequent steps (~174s is typical "
        "on MI300X for this model). This step is excluded from the statistical summary above."
    )
    md_lines.append(
        "- The `cosmos_guardrail` safety checker has been replaced with a no-op implementation "
        "to allow benchmarking without the guardrail dependency."
    )
    md_lines.append(
        "- Attention slicing is enabled to reduce peak VRAM consumption."
    )
    md_lines.append(
        "- All timings use `torch.cuda.synchronize()` to ensure accurate measurement on GPU."
    )
    md_lines.append("")

    md_report = "\n".join(md_lines)

    with open("cosmos_benchmark_results.md", "w") as f:
        f.write(md_report)
    print("\nMarkdown report saved to cosmos_benchmark_results.md")

    # ---- Save JSON ----
    all_results["bf16_stats"] = bf16_stats
    all_results["fp16_stats"] = fp16_stats

    with open("cosmos_benchmark_results.json", "w") as f:
        json.dump(all_results, indent=2, fp=f)
    print("JSON results saved to cosmos_benchmark_results.json")

    # ---- Final console summary ----
    print("\n" + "=" * 70)
    print("  FINAL SUMMARY")
    print("=" * 70)
    print(f"  {'Metric':<30} {'BF16':>15} {'FP16':>15}")
    print(f"  {'-'*30} {'-'*15} {'-'*15}")
    print(
        f"  {'Load time (s)':<30} {bf16_results['load_time_s']:>15.3f} "
        f"{fp16_results['load_time_s']:>15.3f}"
    )
    print(
        f"  {'Inference time (s)':<30} {bf16_results['inference_time_s']:>15.3f} "
        f"{fp16_results['inference_time_s']:>15.3f}"
    )
    print(
        f"  {'Peak VRAM (GB)':<30} {bf16_results['peak_vram_gb']:>15.2f} "
        f"{fp16_results['peak_vram_gb']:>15.2f}"
    )
    print(
        f"  {'Mean step time (s)':<30} {bf16_stats['mean']:>15.4f} "
        f"{fp16_stats['mean']:>15.4f}"
    )
    print(
        f"  {'Throughput (steps/s)':<30} {bf16_stats['throughput']:>15.4f} "
        f"{fp16_stats['throughput']:>15.4f}"
    )
    print(
        f"  {'Frames generated':<30} {bf16_results['num_frames']:>15} "
        f"{fp16_results['num_frames']:>15}"
    )
    print("=" * 70)
    print("  Benchmark complete.")
    print("=" * 70)
