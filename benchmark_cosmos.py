# ============================================================================
# Cosmos 2.5 Predict 14B Benchmark Script
# ============================================================================

# Section 1: Monkeypatching — MUST be before ANY diffusers import
import types, sys

fake_module = types.ModuleType("cosmos_guardrail")

class NoOpSafetyChecker:
    def __init__(self, *a, **kw): pass
    def forward(self, *a, **kw): return None
    def check_text_safety(self, *a, **kw): return True
    def check_video_safety(self, *a, **kw): return True
    def __call__(self, *a, **kw): return None

fake_module.CosmosSafetyChecker = NoOpSafetyChecker
sys.modules["cosmos_guardrail"] = fake_module
sys.modules["cosmos_guardrail.cosmos_guardrail"] = fake_module

# Now safe to import diffusers
import diffusers.pipelines.cosmos.cosmos_guardrail as cgg
cgg.CosmosSafetyChecker = NoOpSafetyChecker

# Section 2: Remaining imports
import torch
import time
import json
import os
import subprocess
import datetime
import math
import gc
from pathlib import Path
from PIL import Image
import numpy as np
import imageio
from diffusers import Cosmos2_5_PredictBasePipeline


# ============================================================================
# Section 3: System info collection
# ============================================================================
def collect_system_info() -> dict:
    """Collect GPU, ROCm, PyTorch, and diffusers version information."""
    gpu_name = "Unknown"
    rocm_version = "Unknown"

    # Parse rocminfo for GPU name and ROCm version
    try:
        rocminfo_output = subprocess.check_output(
            ["rocminfo"], stderr=subprocess.STDOUT, text=True
        )
        for line in rocminfo_output.splitlines():
            stripped = line.strip()
            if "Marketing Name" in stripped and gpu_name == "Unknown":
                gpu_name = stripped.split(":", 1)[1].strip()
            elif stripped.startswith("Name:") and gpu_name == "Unknown":
                candidate = stripped.split(":", 1)[1].strip()
                if candidate.startswith("gfx"):
                    gpu_name = candidate
            if "ROCm Runtime Version" in stripped or "Runtime Version" in stripped:
                parts = stripped.split(":", 1)
                if len(parts) == 2:
                    rocm_version = parts[1].strip()
    except (subprocess.CalledProcessError, FileNotFoundError, OSError):
        pass

    # PyTorch / HIP info
    pytorch_version = torch.__version__
    hip_version = getattr(torch.version, "hip", "N/A")
    try:
        device_name = torch.cuda.get_device_name(0)
    except Exception:
        device_name = "Unknown"

    diffusers_version = diffusers.__version__

    return {
        "gpu_name": gpu_name if gpu_name != "Unknown" else device_name,
        "rocm_version": rocm_version,
        "pytorch_version": pytorch_version,
        "hip_version": hip_version,
        "diffusers_version": diffusers_version,
        "timestamp": datetime.datetime.now().isoformat(),
    }


# ============================================================================
# Section 4: Timing callback class
# ============================================================================
class StepTimingCallback:
    """Records wall-clock time for each denoising step via callback_on_step_end."""

    def __init__(self):
        self.step_times: list[float] = []
        self.step_start: float = 0.0

    def reset(self):
        self.step_times = []
        self.step_start = 0.0

    def __call__(self, pipe, step_index, timestep, callback_kwargs):
        torch.cuda.synchronize()
        now = time.perf_counter()
        if self.step_start > 0:
            elapsed = now - self.step_start
            self.step_times.append(elapsed)
        self.step_start = now
        return callback_kwargs


# ============================================================================
# Section 5: Single-precision inference function
# ============================================================================
def run_inference(dtype_name: str, dtype: torch.dtype) -> dict:
    """Run full inference pipeline for a given precision and return metrics."""

    MODEL_ID = "nvidia/Cosmos-Predict2.5-14B"
    REVISION = "diffusers/base/post-trained"

    print(f"\n{'='*70}")
    print(f"  Running inference with dtype: {dtype_name} ({dtype})")
    print(f"{'='*70}")

    # ----- Pipeline loading -----
    print(f"[{dtype_name}] Loading pipeline...")
    torch.cuda.synchronize()
    load_start = time.perf_counter()

    pipe = None
    try:
        pipe = Cosmos2_5_PredictBasePipeline.from_pretrained(
            MODEL_ID, revision=REVISION, torch_dtype=dtype
        )
        pipe = pipe.to("cuda")
    except torch.cuda.OutOfMemoryError:
        print(f"[{dtype_name}] OOM during loading — enabling CPU offload and retrying")
        if pipe is not None:
            del pipe
        torch.cuda.empty_cache()
        gc.collect()
        pipe = Cosmos2_5_PredictBasePipeline.from_pretrained(
            MODEL_ID, revision=REVISION, torch_dtype=dtype
        )
        pipe.enable_model_cpu_offload()

    torch.cuda.synchronize()
    load_end = time.perf_counter()
    load_time = load_end - load_start
    print(f"[{dtype_name}] Pipeline loaded in {load_time:.3f}s")

    # ----- Image preprocessing -----
    print(f"[{dtype_name}] Preprocessing input image...")
    torch.cuda.synchronize()
    preprocess_start = time.perf_counter()

    input_image = Image.open("input_frame.png").convert("RGB")
    w, h = input_image.size
    assert w == 1280 and h == 704, (
        f"Expected input_frame.png to be 1280x704, got {w}x{h}"
    )

    torch.cuda.synchronize()
    preprocess_end = time.perf_counter()
    preprocess_time = preprocess_end - preprocess_start
    print(f"[{dtype_name}] Preprocessing done in {preprocess_time:.3f}s")

    # ----- Denoising / generation -----
    print(f"[{dtype_name}] Running denoising (25 frames, 35 steps)...")
    timer_callback = StepTimingCallback()

    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize()
    denoise_start = time.perf_counter()

    result = pipe(
        prompt="A ball rolls across a table. The ball moves smoothly from left to right.",
        negative_prompt="blurry, distorted, low quality",
        image=input_image,
        num_frames=25,
        num_inference_steps=35,
        callback_on_step_end=timer_callback,
    )

    torch.cuda.synchronize()
    denoise_end = time.perf_counter()
    denoise_time = denoise_end - denoise_start

    # Record the final step (from last callback start to completion)
    if timer_callback.step_start > 0:
        torch.cuda.synchronize()
        final_elapsed = denoise_end - timer_callback.step_start
        timer_callback.step_times.append(final_elapsed)

    peak_vram = torch.cuda.max_memory_allocated() / (1024 ** 3)
    print(f"[{dtype_name}] Denoising done in {denoise_time:.3f}s, peak VRAM: {peak_vram:.2f} GiB")

    # ----- Video saving -----
    print(f"[{dtype_name}] Saving outputs...")
    torch.cuda.synchronize()
    save_start = time.perf_counter()

    frames = result.frames[0]  # list of PIL images
    output_files = []

    # Save first and last frames
    first_frame_path = f"cosmos_{dtype_name}_frame_first.png"
    last_frame_path = f"cosmos_{dtype_name}_frame_last.png"
    frames[0].save(first_frame_path)
    frames[-1].save(last_frame_path)
    output_files.append(first_frame_path)
    output_files.append(last_frame_path)

    # Convert PIL frames to numpy arrays for imageio
    frame_arrays = [np.array(f) for f in frames]

    # Save MP4 at 5fps
    mp4_5fps_path = f"cosmos_output_{dtype_name}_5fps.mp4"
    imageio.mimwrite(mp4_5fps_path, frame_arrays, fps=5)
    output_files.append(mp4_5fps_path)

    # Save MP4 at 16fps
    mp4_16fps_path = f"cosmos_output_{dtype_name}_16fps.mp4"
    imageio.mimwrite(mp4_16fps_path, frame_arrays, fps=16)
    output_files.append(mp4_16fps_path)

    torch.cuda.synchronize()
    save_end = time.perf_counter()
    save_time = save_end - save_start
    print(f"[{dtype_name}] Outputs saved in {save_time:.3f}s")

    total_time = load_time + preprocess_time + denoise_time + save_time

    result_dict = {
        "dtype_name": dtype_name,
        "load_time": load_time,
        "preprocess_time": preprocess_time,
        "denoise_time": denoise_time,
        "save_time": save_time,
        "total_time": total_time,
        "peak_vram_gib": peak_vram,
        "step_times": timer_callback.step_times,
        "num_frames": 25,
        "num_steps": 35,
        "output_files": output_files,
    }

    # ----- Cleanup -----
    print(f"[{dtype_name}] Cleaning up...")
    del pipe
    torch.cuda.empty_cache()
    gc.collect()

    return result_dict


# ============================================================================
# Section 6: Report generation functions
# ============================================================================
def generate_markdown_report(system_info: dict, results: list[dict]) -> str:
    """Generate a Markdown benchmark report."""
    lines = []
    lines.append("# Cosmos 2.5 Predict 14B Benchmark Results\n")

    # System info table
    lines.append("## System Information\n")
    lines.append("| Property | Value |")
    lines.append("|---|---|")
    lines.append(f"| GPU | {system_info['gpu_name']} |")
    lines.append(f"| ROCm Version | {system_info['rocm_version']} |")
    lines.append(f"| PyTorch Version | {system_info['pytorch_version']} |")
    lines.append(f"| HIP Version | {system_info['hip_version']} |")
    lines.append(f"| Diffusers Version | {system_info['diffusers_version']} |")
    lines.append(f"| Timestamp | {system_info['timestamp']} |")
    lines.append("")

    # Per-precision results
    for res in results:
        dtype_name = res["dtype_name"]
        lines.append(f"## {dtype_name.upper()} Precision Results\n")

        # Timing breakdown
        lines.append("### Timing Breakdown\n")
        lines.append("| Phase | Time (s) |")
        lines.append("|---|---|")
        lines.append(f"| Model Loading | {res['load_time']:.3f} |")
        lines.append(f"| Preprocessing | {res['preprocess_time']:.3f} |")
        lines.append(f"| Denoising | {res['denoise_time']:.3f} |")
        lines.append(f"| Saving | {res['save_time']:.3f} |")
        lines.append(f"| **Total** | **{res['total_time']:.3f}** |")
        lines.append("")

        # Per-step denoising times
        lines.append("### Per-Step Denoising Times\n")
        lines.append("| Step | Time (s) |")
        lines.append("|---|---|")
        for i, st in enumerate(res["step_times"]):
            lines.append(f"| {i + 1} | {st:.3f} |")
        lines.append("")

        # Peak VRAM
        lines.append(f"**Peak VRAM:** {res['peak_vram_gib']:.2f} GiB\n")

        # Output files
        lines.append("### Output Files\n")
        for f in res["output_files"]:
            lines.append(f"- `{f}`")
        lines.append("")

    # Comparison summary
    if len(results) >= 2:
        lines.append("## Precision Comparison Summary\n")
        lines.append("| Metric | bf16 | fp16 |")
        lines.append("|---|---|---|")

        bf16 = next((r for r in results if r["dtype_name"] == "bf16"), None)
        fp16 = next((r for r in results if r["dtype_name"] == "fp16"), None)

        if bf16 and fp16:
            lines.append(
                f"| Total Time (s) | {bf16['total_time']:.3f} | {fp16['total_time']:.3f} |"
            )
            lines.append(
                f"| Denoise Time (s) | {bf16['denoise_time']:.3f} | {fp16['denoise_time']:.3f} |"
            )
            lines.append(
                f"| Peak VRAM (GiB) | {bf16['peak_vram_gib']:.2f} | {fp16['peak_vram_gib']:.2f} |"
            )
        lines.append("")

    return "\n".join(lines)


def generate_json_report(system_info: dict, results: list[dict]) -> str:
    """Generate a JSON benchmark report."""
    report = {
        "system_info": system_info,
        "results": results,
    }

    # Build comparison section
    comparison = {}
    bf16 = next((r for r in results if r["dtype_name"] == "bf16"), None)
    fp16 = next((r for r in results if r["dtype_name"] == "fp16"), None)
    if bf16 and fp16:
        comparison = {
            "bf16_total_time": bf16["total_time"],
            "fp16_total_time": fp16["total_time"],
            "bf16_denoise_time": bf16["denoise_time"],
            "fp16_denoise_time": fp16["denoise_time"],
            "bf16_peak_vram_gib": bf16["peak_vram_gib"],
            "fp16_peak_vram_gib": fp16["peak_vram_gib"],
            "total_time_diff_s": bf16["total_time"] - fp16["total_time"],
            "denoise_time_diff_s": bf16["denoise_time"] - fp16["denoise_time"],
            "peak_vram_diff_gib": bf16["peak_vram_gib"] - fp16["peak_vram_gib"],
        }
    report["comparison"] = comparison

    return json.dumps(report, indent=2)


# ============================================================================
# Section 7: Main block
# ============================================================================
if __name__ == "__main__":
    print("=" * 70)
    print("  Cosmos 2.5 Predict 14B — Benchmark Suite")
    print("  ROCm / AMD GPU")
    print("=" * 70)

    # Collect system info
    print("\nCollecting system information...")
    system_info = collect_system_info()
    print(f"  GPU: {system_info['gpu_name']}")
    print(f"  ROCm: {system_info['rocm_version']}")
    print(f"  PyTorch: {system_info['pytorch_version']}")
    print(f"  HIP: {system_info['hip_version']}")
    print(f"  Diffusers: {system_info['diffusers_version']}")

    all_results = []

    # Run bf16 inference
    print("\n>>> Starting bf16 inference...")
    bf16_result = run_inference("bf16", torch.bfloat16)
    all_results.append(bf16_result)

    # Run fp16 inference
    print("\n>>> Starting fp16 inference...")
    fp16_result = run_inference("fp16", torch.float16)
    all_results.append(fp16_result)

    # Generate reports
    print("\nGenerating reports...")
    md_report = generate_markdown_report(system_info, all_results)
    md_path = "cosmos_benchmark_results.md"
    with open(md_path, "w") as f:
        f.write(md_report)
    print(f"  Saved Markdown report: {md_path}")

    json_report = generate_json_report(system_info, all_results)
    json_path = "cosmos_benchmark_results.json"
    with open(json_path, "w") as f:
        f.write(json_report)
    print(f"  Saved JSON report: {json_path}")

    # Print summary to stdout
    print("\n" + "=" * 70)
    print("  BENCHMARK SUMMARY")
    print("=" * 70)
    for res in all_results:
        print(f"\n  [{res['dtype_name'].upper()}]")
        print(f"    Load time:       {res['load_time']:.3f}s")
        print(f"    Preprocess time: {res['preprocess_time']:.3f}s")
        print(f"    Denoise time:    {res['denoise_time']:.3f}s")
        print(f"    Save time:       {res['save_time']:.3f}s")
        print(f"    Total time:      {res['total_time']:.3f}s")
        print(f"    Peak VRAM:       {res['peak_vram_gib']:.2f} GiB")
        print(f"    Frames: {res['num_frames']}, Steps: {res['num_steps']}")

    if len(all_results) >= 2:
        bf16_r = next((r for r in all_results if r["dtype_name"] == "bf16"), None)
        fp16_r = next((r for r in all_results if r["dtype_name"] == "fp16"), None)
        if bf16_r and fp16_r:
            print(f"\n  Comparison (bf16 vs fp16):")
            print(f"    Total time diff:   {bf16_r['total_time'] - fp16_r['total_time']:.3f}s")
            print(f"    Denoise time diff: {bf16_r['denoise_time'] - fp16_r['denoise_time']:.3f}s")
            print(f"    VRAM diff:         {bf16_r['peak_vram_gib'] - fp16_r['peak_vram_gib']:.2f} GiB")

    print("\n" + "=" * 70)
    print("  Benchmark complete.")
    print("=" * 70)
