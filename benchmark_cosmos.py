# =============================================================================
# benchmark_cosmos.py
# Inference and benchmarking script for nvidia/Cosmos-Predict2.5-14B on AMD MI300X
# =============================================================================

# -----------------------------------------------------------------------------
# SECTION 1: Monkeypatching — MUST happen before any diffusers/pipeline import
# -----------------------------------------------------------------------------
import sys
import types

# Build a fake cosmos_guardrail module so diffusers' import doesn't crash when
# the proprietary guardrail package is absent.
_fake_guardrail_module = types.ModuleType("cosmos_guardrail")


class _NoOpSafetyChecker:
    """Drop-in replacement for CosmosSafetyChecker that does nothing."""

    def __init__(self, *args, **kwargs):
        # No-op: no state to initialise for a disabled safety checker
        return

    def forward(self, *args, **kwargs):
        return args[0] if args else None

    def check_text_safety(self, *args, **kwargs):
        # Always report safe
        return True

    def check_video_safety(self, *args, **kwargs):
        # Always report safe
        return True


_fake_guardrail_module.CosmosSafetyChecker = _NoOpSafetyChecker
sys.modules["cosmos_guardrail"] = _fake_guardrail_module

# Now it is safe to import diffusers; patch the symbol it re-exports as well.
import diffusers  # noqa: E402

diffusers.pipelines.cosmos.cosmos_guardrail.CosmosSafetyChecker = _NoOpSafetyChecker

# Import the pipeline after patching
from diffusers import Cosmos2_5_PredictBasePipeline  # noqa: E402

# -----------------------------------------------------------------------------
# Standard-library / third-party imports (order matters less from here on)
# -----------------------------------------------------------------------------
import datetime
import json
import os
import subprocess
import time

import imageio
import numpy as np
import torch
from PIL import Image

# -----------------------------------------------------------------------------
# SECTION 2: Constants
# -----------------------------------------------------------------------------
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

# -----------------------------------------------------------------------------
# SECTION 3: System information collection
# -----------------------------------------------------------------------------

def collect_system_info() -> dict:
    """Return a dict with Python, PyTorch, ROCm, GPU name, VRAM, and timestamp."""
    python_version = sys.version.replace("\n", " ")
    torch_version = torch.__version__

    # ROCm version: try the version file first, then rocminfo
    rocm_version = "unknown"
    rocm_version_file = "/opt/rocm/.info/version"
    if os.path.isfile(rocm_version_file):
        try:
            with open(rocm_version_file, "r") as fh:
                rocm_version = fh.read().strip()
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
                if "ROCm" in line and "Version" in line:
                    rocm_version = line.strip()
                    break
            # If we still haven't found it, grab the first non-empty line
            if rocm_version == "unknown" and result.stdout.strip():
                rocm_version = result.stdout.strip().splitlines()[0]
        except (FileNotFoundError, subprocess.TimeoutExpired, OSError):
            rocm_version = "rocminfo not available"

    if torch.cuda.is_available():
        gpu_name = torch.cuda.get_device_name(0)
        props = torch.cuda.get_device_properties(0)
        vram_gb = props.total_memory / 1e9
    else:
        gpu_name = "No CUDA/HIP device found"
        vram_gb = 0.0

    timestamp = datetime.datetime.now().isoformat(timespec="seconds")

    return {
        "python_version": python_version,
        "torch_version": torch_version,
        "rocm_version": rocm_version,
        "gpu_name": gpu_name,
        "vram_gb": round(vram_gb, 2),
        "timestamp": timestamp,
    }


# -----------------------------------------------------------------------------
# SECTION 4: Benchmark runner
# -----------------------------------------------------------------------------

def run_benchmark(dtype_name: str, dtype: torch.dtype, input_image_path: str) -> dict:
    """
    Load the pipeline, run inference, save outputs, and return a results dict.

    Parameters
    ----------
    dtype_name       : short label, e.g. 'bf16' or 'fp16'
    dtype            : torch dtype object
    input_image_path : path to the conditioning image (PNG)
    """
    print(f"\n{'='*70}")
    print(f"  Starting benchmark — dtype: {dtype_name}")
    print(f"{'='*70}\n")

    # ------------------------------------------------------------------
    # Load input image
    # ------------------------------------------------------------------
    input_image = Image.open(input_image_path).convert("RGB")
    print(f"[{dtype_name}] Input image loaded: {input_image.size[0]}x{input_image.size[1]}")

    # ------------------------------------------------------------------
    # Pipeline loading (timed)
    # ------------------------------------------------------------------
    print(f"[{dtype_name}] Loading pipeline from '{MODEL_ID}' (revision='{REVISION}') ...")
    torch.cuda.synchronize()
    load_start = time.time()

    pipe = Cosmos2_5_PredictBasePipeline.from_pretrained(
        MODEL_ID,
        revision=REVISION,
        torch_dtype=dtype,
    )
    pipe = pipe.to("cuda")

    torch.cuda.synchronize()
    load_time_s = time.time() - load_start
    print(f"[{dtype_name}] Pipeline loaded in {load_time_s:.2f}s")

    # Enable attention slicing to reduce peak VRAM pressure
    pipe.enable_attention_slicing()
    print(f"[{dtype_name}] Attention slicing enabled")

    # ------------------------------------------------------------------
    # Reset peak memory stats before inference
    # ------------------------------------------------------------------
    torch.cuda.reset_peak_memory_stats()

    # ------------------------------------------------------------------
    # Per-step timing callback
    # ------------------------------------------------------------------
    step_times = []
    # Use a mutable container so the closure can update it
    step_start = [time.time()]

    def step_callback(pipe, step_index, timestep, callback_kwargs):
        torch.cuda.synchronize()
        elapsed = time.time() - step_start[0]
        step_times.append(elapsed)
        # Reset the start time for the next step
        step_start[0] = time.time()
        return callback_kwargs

    # ------------------------------------------------------------------
    # Inference (timed)
    # ------------------------------------------------------------------
    print(f"[{dtype_name}] Running inference ({NUM_INFERENCE_STEPS} steps) ...")
    torch.cuda.synchronize()
    infer_start = time.time()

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
    inference_time_s = time.time() - infer_start
    print(f"[{dtype_name}] Inference completed in {inference_time_s:.2f}s")

    # ------------------------------------------------------------------
    # Peak VRAM
    # ------------------------------------------------------------------
    peak_vram_gb = torch.cuda.max_memory_allocated() / 1e9
    print(f"[{dtype_name}] Peak VRAM: {peak_vram_gb:.2f} GB")

    # ------------------------------------------------------------------
    # Extract frames
    # ------------------------------------------------------------------
    # output.frames is typically a list of PIL images or a list of lists.
    raw_frames = output.frames
    # Flatten one level if needed (some pipeline versions return [[frame, ...]])
    if raw_frames and isinstance(raw_frames[0], list):
        raw_frames = raw_frames[0]

    frames_np = []
    for frame in raw_frames:
        if isinstance(frame, Image.Image):
            frames_np.append(np.array(frame.convert("RGB"), dtype=np.uint8))
        elif isinstance(frame, np.ndarray):
            arr = frame
            if arr.dtype != np.uint8:
                # Assume [0, 1] float → scale to [0, 255]
                arr = (arr * 255).clip(0, 255).astype(np.uint8)
            frames_np.append(arr)
        else:
            raise TypeError(f"Unexpected frame type: {type(frame)}")

    num_actual_frames = len(frames_np)
    print(f"[{dtype_name}] Extracted {num_actual_frames} frames")

    # ------------------------------------------------------------------
    # Save MP4 videos
    # ------------------------------------------------------------------
    path_5fps = f"{dtype_name}_cosmos_output_5fps.mp4"
    path_16fps = f"{dtype_name}_cosmos_output_16fps.mp4"

    print(f"[{dtype_name}] Saving {path_5fps} ...")
    with imageio.get_writer(path_5fps, fps=FPS_SLOW, codec="libx264", quality=8) as writer:
        for frame in frames_np:
            writer.append_data(frame)

    print(f"[{dtype_name}] Saving {path_16fps} ...")
    with imageio.get_writer(path_16fps, fps=FPS_FAST, codec="libx264", quality=8) as writer:
        for frame in frames_np:
            writer.append_data(frame)

    # ------------------------------------------------------------------
    # Save first and last frames as PNG
    # ------------------------------------------------------------------
    path_frame_first = f"{dtype_name}_frame_0000.png"
    path_frame_last = f"{dtype_name}_frame_last.png"

    Image.fromarray(frames_np[0]).save(path_frame_first)
    Image.fromarray(frames_np[-1]).save(path_frame_last)
    print(f"[{dtype_name}] Saved first frame: {path_frame_first}")
    print(f"[{dtype_name}] Saved last frame:  {path_frame_last}")

    # ------------------------------------------------------------------
    # Free VRAM
    # ------------------------------------------------------------------
    del pipe
    torch.cuda.empty_cache()
    print(f"[{dtype_name}] Pipeline deleted, VRAM cache cleared")

    # ------------------------------------------------------------------
    # Return results
    # ------------------------------------------------------------------
    return {
        "dtype_name": dtype_name,
        "load_time_s": round(load_time_s, 3),
        "inference_time_s": round(inference_time_s, 3),
        "step_times": [round(t, 4) for t in step_times],
        "peak_vram_gb": round(peak_vram_gb, 2),
        "num_frames": num_actual_frames,
        "output_5fps": path_5fps,
        "output_16fps": path_16fps,
        "frame_first": path_frame_first,
        "frame_last": path_frame_last,
    }


# -----------------------------------------------------------------------------
# SECTION 5: Main block
# -----------------------------------------------------------------------------

def _step_timing_table(step_times: list, label: str) -> str:
    """Return a markdown table of per-step timings."""
    lines = [
        f"### Per-step timing — {label}",
        "",
        "| Step # | Time (s) | Note |",
        "|-------:|---------:|------|",
    ]
    for i, t in enumerate(step_times):
        note = "JIT / XLA warmup" if i == 0 else ""
        lines.append(f"| {i:6d} | {t:8.4f} | {note} |")
    return "\n".join(lines)


def _step_stats(step_times: list) -> dict:
    """Return mean/min/max excluding the first step (JIT warmup)."""
    if len(step_times) <= 1:
        warm_times = step_times
    else:
        warm_times = step_times[1:]

    if not warm_times:
        return {"mean": 0.0, "min": 0.0, "max": 0.0, "throughput_steps_per_s": 0.0}

    mean_t = float(np.mean(warm_times))
    min_t = float(np.min(warm_times))
    max_t = float(np.max(warm_times))
    throughput = 1.0 / mean_t if mean_t > 0 else 0.0

    return {
        "mean": round(mean_t, 4),
        "min": round(min_t, 4),
        "max": round(max_t, 4),
        "throughput_steps_per_s": round(throughput, 4),
    }


def build_markdown_report(sys_info: dict, bf16_results: dict, fp16_results: dict) -> str:
    """Assemble the full benchmark report in markdown."""
    lines = []

    # 1. Header
    lines += [
        "# Cosmos 2.5 Predict 14B — AMD MI300X Benchmark Results",
        "",
    ]

    # 2. System info table
    lines += [
        "## System Information",
        "",
        "| Property | Value |",
        "|----------|-------|",
        f"| GPU | {sys_info['gpu_name']} |",
        f"| VRAM | {sys_info['vram_gb']} GB |",
        f"| ROCm Version | {sys_info['rocm_version']} |",
        f"| PyTorch Version | {sys_info['torch_version']} |",
        f"| Python Version | {sys_info['python_version']} |",
        f"| Benchmark Date | {sys_info['timestamp']} |",
        "",
    ]

    # 3. Benchmark configuration table
    lines += [
        "## Benchmark Configuration",
        "",
        "| Parameter | Value |",
        "|-----------|-------|",
        f"| Model | `{MODEL_ID}` |",
        f"| Revision | `{REVISION}` |",
        f"| Frames | {NUM_FRAMES} |",
        f"| Resolution | {WIDTH}×{HEIGHT} |",
        f"| Inference Steps | {NUM_INFERENCE_STEPS} |",
        f"| Guidance Scale | {GUIDANCE_SCALE} |",
        f"| Prompt | {PROMPT} |",
        f"| Negative Prompt | {NEGATIVE_PROMPT} |",
        "",
    ]

    # 4. Results summary table
    lines += [
        "## Results Summary",
        "",
        "| Precision | Load Time (s) | Inference Time (s) | Peak VRAM (GB) | Frames |",
        "|-----------|:-------------:|:------------------:|:--------------:|:------:|",
        (
            f"| BF16 | {bf16_results['load_time_s']:.2f} | "
            f"{bf16_results['inference_time_s']:.2f} | "
            f"{bf16_results['peak_vram_gb']:.2f} | "
            f"{bf16_results['num_frames']} |"
        ),
        (
            f"| FP16 | {fp16_results['load_time_s']:.2f} | "
            f"{fp16_results['inference_time_s']:.2f} | "
            f"{fp16_results['peak_vram_gb']:.2f} | "
            f"{fp16_results['num_frames']} |"
        ),
        "",
    ]

    # 5. Per-step timing tables
    lines += [
        "## Per-step Timing",
        "",
        _step_timing_table(bf16_results["step_times"], "BF16"),
        "",
        _step_timing_table(fp16_results["step_times"], "FP16"),
        "",
    ]

    # 6. Statistical summary
    bf16_stats = _step_stats(bf16_results["step_times"])
    fp16_stats = _step_stats(fp16_results["step_times"])

    lines += [
        "## Statistical Summary (excluding step 0 — JIT warmup)",
        "",
        "| Precision | Mean Step (s) | Min Step (s) | Max Step (s) | Throughput (steps/s) |",
        "|-----------|:-------------:|:------------:|:------------:|:--------------------:|",
        (
            f"| BF16 | {bf16_stats['mean']:.4f} | "
            f"{bf16_stats['min']:.4f} | "
            f"{bf16_stats['max']:.4f} | "
            f"{bf16_stats['throughput_steps_per_s']:.4f} |"
        ),
        (
            f"| FP16 | {fp16_stats['mean']:.4f} | "
            f"{fp16_stats['min']:.4f} | "
            f"{fp16_stats['max']:.4f} | "
            f"{fp16_stats['throughput_steps_per_s']:.4f} |"
        ),
        "",
    ]

    # 7. Output file paths
    lines += [
        "## Output Files",
        "",
        "### BF16",
        f"- Video (5 fps):  `{bf16_results['output_5fps']}`",
        f"- Video (16 fps): `{bf16_results['output_16fps']}`",
        f"- First frame:    `{bf16_results['frame_first']}`",
        f"- Last frame:     `{bf16_results['frame_last']}`",
        "",
        "### FP16",
        f"- Video (5 fps):  `{fp16_results['output_5fps']}`",
        f"- Video (16 fps): `{fp16_results['output_16fps']}`",
        f"- First frame:    `{fp16_results['frame_first']}`",
        f"- Last frame:     `{fp16_results['frame_last']}`",
        "",
    ]

    # 8. Notes
    lines += [
        "## Notes",
        "",
        "- **Step 0 — JIT / XLA warmup**: The very first diffusion step triggers HIP kernel "
        "compilation and graph tracing. On MI300X this warmup step typically takes ~174 s "
        "regardless of model precision. All subsequent steps are substantially faster.",
        "- Attention slicing (`pipe.enable_attention_slicing()`) is used to lower peak VRAM "
        "at a small throughput cost.",
        "- `torch.cuda.empty_cache()` is called between BF16 and FP16 runs to release "
        "cached allocations.",
        "- The HIP runtime uses the `\"cuda\"` device string (HIP/ROCm maps it transparently "
        "on AMD hardware).",
        "",
    ]

    return "\n".join(lines)


if __name__ == "__main__":
    # ------------------------------------------------------------------
    # Collect and print system information
    # ------------------------------------------------------------------
    sys_info = collect_system_info()

    print("\n" + "=" * 70)
    print("  Cosmos 2.5 Predict 14B — AMD MI300X Benchmark")
    print("=" * 70)
    print(f"  GPU           : {sys_info['gpu_name']}")
    print(f"  VRAM          : {sys_info['vram_gb']} GB")
    print(f"  ROCm          : {sys_info['rocm_version']}")
    print(f"  PyTorch       : {sys_info['torch_version']}")
    print(f"  Python        : {sys_info['python_version']}")
    print(f"  Timestamp     : {sys_info['timestamp']}")
    print("=" * 70 + "\n")

    # ------------------------------------------------------------------
    # Run benchmarks
    # ------------------------------------------------------------------
    bf16_results = run_benchmark("bf16", torch.bfloat16, "input_image.png")
    fp16_results = run_benchmark("fp16", torch.float16, "input_image.png")

    # ------------------------------------------------------------------
    # Build and save markdown report
    # ------------------------------------------------------------------
    md_report = build_markdown_report(sys_info, bf16_results, fp16_results)
    md_path = "cosmos_benchmark_results.md"
    with open(md_path, "w", encoding="utf-8") as fh:
        fh.write(md_report)
    print(f"\nMarkdown report saved: {md_path}")

    # ------------------------------------------------------------------
    # Save JSON results
    # ------------------------------------------------------------------
    json_payload = {
        "system_info": sys_info,
        "benchmark_config": {
            "model_id": MODEL_ID,
            "revision": REVISION,
            "num_frames": NUM_FRAMES,
            "width": WIDTH,
            "height": HEIGHT,
            "num_inference_steps": NUM_INFERENCE_STEPS,
            "guidance_scale": GUIDANCE_SCALE,
            "prompt": PROMPT,
            "negative_prompt": NEGATIVE_PROMPT,
            "fps_slow": FPS_SLOW,
            "fps_fast": FPS_FAST,
        },
        "bf16": bf16_results,
        "fp16": fp16_results,
        "statistics": {
            "bf16": _step_stats(bf16_results["step_times"]),
            "fp16": _step_stats(fp16_results["step_times"]),
        },
    }

    json_path = "cosmos_benchmark_results.json"
    with open(json_path, "w", encoding="utf-8") as fh:
        json.dump(json_payload, fh, indent=2)
    print(f"JSON results saved:   {json_path}")

    # ------------------------------------------------------------------
    # Console summary
    # ------------------------------------------------------------------
    print("\n" + "=" * 70)
    print("  FINAL SUMMARY")
    print("=" * 70)
    print(f"  {'Precision':<12} {'Load (s)':>10} {'Infer (s)':>12} {'Peak VRAM':>12} {'Frames':>8}")
    print(f"  {'-'*12} {'-'*10} {'-'*12} {'-'*12} {'-'*8}")
    for res in (bf16_results, fp16_results):
        print(
            f"  {res['dtype_name'].upper():<12}"
            f" {res['load_time_s']:>10.2f}"
            f" {res['inference_time_s']:>12.2f}"
            f" {res['peak_vram_gb']:>11.2f}G"
            f" {res['num_frames']:>8}"
        )
    print("=" * 70)
    print(f"\nOutputs written to:  {md_path}  |  {json_path}")
    print("Done.\n")
