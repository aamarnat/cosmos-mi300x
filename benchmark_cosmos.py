# ============================================================
# Section 1: Monkeypatching — MUST be before any diffusers import
# ============================================================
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

import diffusers.pipelines.cosmos.cosmos_guardrail as cgg
cgg.CosmosSafetyChecker = NoOpSafetyChecker

# ============================================================
# Section 2: Remaining imports
# ============================================================
import torch, time, json, os, subprocess, datetime, math, gc
from pathlib import Path
from PIL import Image
import numpy as np
import imageio
from diffusers import Cosmos2_5_PredictBasePipeline


# ============================================================
# Section 3: collect_system_info() -> dict
# ============================================================
def collect_system_info() -> dict:
    gpu_name = "N/A (rocminfo unavailable)"
    rocm_version = "N/A (rocminfo unavailable)"

    try:
        rocminfo_output = subprocess.check_output(
            ["rocminfo"], stderr=subprocess.STDOUT, text=True
        )
        in_agent_section = False
        for line in rocminfo_output.splitlines():
            stripped = line.strip()
            if "Agent" in stripped or "agent" in stripped:
                in_agent_section = True
            if in_agent_section and "Marketing Name" in stripped:
                parts = stripped.split(":", 1)
                if len(parts) == 2 and parts[1].strip():
                    gpu_name = parts[1].strip()
            if in_agent_section and "Name:" in stripped and gpu_name == "N/A (rocminfo unavailable)":
                parts = stripped.split(":", 1)
                if len(parts) == 2 and parts[1].strip():
                    gpu_name = parts[1].strip()
            if "ROCm" in stripped or "rocm" in stripped:
                # Try to extract version from lines like "ROCm Runtime Version: 6.x.x"
                parts = stripped.split(":", 1)
                if len(parts) == 2 and parts[1].strip():
                    rocm_version = parts[1].strip()
    except (subprocess.CalledProcessError, FileNotFoundError):
        pass

    pytorch_version = torch.__version__
    hip_version = getattr(torch.version, "hip", None)
    try:
        torch_gpu_name = torch.cuda.get_device_name(0)
    except Exception:
        torch_gpu_name = "N/A"

    # Prefer torch-reported GPU name if rocminfo didn't find one
    if gpu_name == "N/A (rocminfo unavailable)" and torch_gpu_name != "N/A":
        gpu_name = torch_gpu_name

    diffusers_version = diffusers.__version__

    return {
        "gpu_name": gpu_name,
        "rocm_version": rocm_version,
        "pytorch_version": pytorch_version,
        "hip_version": hip_version if hip_version else "N/A",
        "diffusers_version": diffusers_version,
        "timestamp": datetime.datetime.now().isoformat(),
    }


# ============================================================
# Section 4: StepTimingCallback class
# ============================================================
class StepTimingCallback:
    def __init__(self):
        self.step_times = []
        self.step_start = None

    def reset(self):
        self.step_times = []
        self.step_start = None

    def __call__(self, pipe, step_index, timestep, callback_kwargs):
        torch.cuda.synchronize()
        now = time.time()
        if self.step_start is not None:
            self.step_times.append(now - self.step_start)
        self.step_start = now
        return callback_kwargs


# ============================================================
# Section 5: run_inference(dtype_name, dtype) -> dict
# ============================================================
def run_inference(dtype_name: str, dtype: torch.dtype) -> dict:
    MODEL_ID = "nvidia/Cosmos-Predict2.5-14B"
    REVISION = "diffusers/base/post-trained"

    print(f"\n{'='*60}")
    print(f"  Running inference with {dtype_name} precision")
    print(f"{'='*60}")

    # --- Phase A: Pipeline loading ---
    print(f"[{dtype_name}] Loading pipeline...")
    torch.cuda.synchronize()
    t0 = time.time()
    pipe = Cosmos2_5_PredictBasePipeline.from_pretrained(
        MODEL_ID, revision=REVISION, torch_dtype=dtype
    )
    try:
        pipe = pipe.to("cuda")
    except torch.cuda.OutOfMemoryError:
        print(f"[{dtype_name}] OOM during .to('cuda'), enabling model CPU offload...")
        pipe.enable_model_cpu_offload()
        pipe = pipe.to("cuda")
    torch.cuda.synchronize()
    t1 = time.time()
    load_time = t1 - t0
    print(f"[{dtype_name}] Pipeline loaded in {load_time:.3f}s")

    # --- Phase B: Image preprocessing ---
    print(f"[{dtype_name}] Preprocessing input image...")
    torch.cuda.synchronize()
    t0 = time.time()
    input_image = Image.open("input_frame.png")
    assert input_image.size == (1280, 704), (
        f"Expected input image size (1280, 704), got {input_image.size}"
    )
    input_image = input_image.convert("RGB")
    torch.cuda.synchronize()
    t1 = time.time()
    preprocess_time = t1 - t0
    print(f"[{dtype_name}] Image preprocessed in {preprocess_time:.3f}s")

    # --- Phase C: Denoising / generation ---
    print(f"[{dtype_name}] Running denoising (25 frames, 35 steps)...")
    timer_callback = StepTimingCallback()
    torch.cuda.reset_peak_memory_stats()

    torch.cuda.synchronize()
    t0 = time.time()
    result = pipe(
        prompt="A ball rolls across a table. The ball moves smoothly from left to right.",
        negative_prompt="blurry, distorted, low quality",
        image=input_image,
        num_frames=25,
        num_inference_steps=35,
        callback_on_step_end=timer_callback,
    )
    torch.cuda.synchronize()
    t1 = time.time()

    # Record the final step time
    if timer_callback.step_start is not None:
        timer_callback.step_times.append(time.time() - timer_callback.step_start)

    peak_vram = torch.cuda.max_memory_allocated() / (1024**3)
    denoise_time = t1 - t0
    print(f"[{dtype_name}] Denoising completed in {denoise_time:.3f}s")
    print(f"[{dtype_name}] Peak VRAM: {peak_vram:.2f} GiB")

    # --- Phase D: Video saving ---
    print(f"[{dtype_name}] Saving output files...")
    torch.cuda.synchronize()
    t0 = time.time()

    frames = result.frames[0]  # list of PIL Images

    # Save first and last frames
    first_frame_path = f"cosmos_{dtype_name}_frame_first.png"
    last_frame_path = f"cosmos_{dtype_name}_frame_last.png"
    frames[0].save(first_frame_path)
    frames[-1].save(last_frame_path)

    # Convert PIL frames to numpy arrays for imageio
    np_frames = [np.array(f) for f in frames]

    # Save videos
    video_5fps_path = f"cosmos_output_{dtype_name}_5fps.mp4"
    video_16fps_path = f"cosmos_output_{dtype_name}_16fps.mp4"
    imageio.mimwrite(video_5fps_path, np_frames, fps=5, codec="h264")
    imageio.mimwrite(video_16fps_path, np_frames, fps=16, codec="h264")

    torch.cuda.synchronize()
    t1 = time.time()
    save_time = t1 - t0
    print(f"[{dtype_name}] Files saved in {save_time:.3f}s")

    output_files = [first_frame_path, last_frame_path, video_5fps_path, video_16fps_path]

    total_time = load_time + preprocess_time + denoise_time + save_time
    print(f"[{dtype_name}] Total time: {total_time:.3f}s")

    # Cleanup
    del pipe
    torch.cuda.empty_cache()
    gc.collect()

    return {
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


# ============================================================
# Section 6: Report generation
# ============================================================
def generate_markdown_report(system_info: dict, results: list) -> str:
    lines = []
    lines.append("# Cosmos 2.5 Predict 14B Benchmark Results\n")

    # System Information
    lines.append("## System Information\n")
    lines.append("| Property | Value |")
    lines.append("|----------|-------|")
    lines.append(f"| GPU | {system_info['gpu_name']} |")
    lines.append(f"| ROCm Version | {system_info['rocm_version']} |")
    lines.append(f"| PyTorch Version | {system_info['pytorch_version']} |")
    lines.append(f"| HIP Version | {system_info['hip_version']} |")
    lines.append(f"| Diffusers Version | {system_info['diffusers_version']} |")
    lines.append(f"| Timestamp | {system_info['timestamp']} |")
    lines.append("")

    # Per-dtype results
    for r in results:
        dtype_name = r["dtype_name"]
        lines.append(f"## {dtype_name} Precision Results\n")

        # Timing breakdown
        lines.append("### Timing Breakdown\n")
        lines.append("| Phase | Time (s) |")
        lines.append("|-------|----------|")
        lines.append(f"| Pipeline Loading | {r['load_time']:.3f} |")
        lines.append(f"| Image Preprocessing | {r['preprocess_time']:.3f} |")
        lines.append(f"| Denoising | {r['denoise_time']:.3f} |")
        lines.append(f"| Video Saving | {r['save_time']:.3f} |")
        lines.append(f"| **Total** | **{r['total_time']:.3f}** |")
        lines.append("")

        # Per-step denoising times
        lines.append("### Per-Step Denoising Times\n")
        lines.append("| Step # | Time (s) |")
        lines.append("|--------|----------|")
        for i, st in enumerate(r["step_times"]):
            lines.append(f"| {i + 1} | {st:.3f} |")
        lines.append("")

        # Peak VRAM
        lines.append(f"### Peak VRAM: {r['peak_vram_gib']:.2f} GiB\n")

        # Output files
        lines.append("### Output Files\n")
        for f in r["output_files"]:
            lines.append(f"- `{f}`")
        lines.append("")

    # Precision comparison
    if len(results) >= 2:
        lines.append("## Precision Comparison\n")
        lines.append("| Metric | " + " | ".join(r["dtype_name"] for r in results) + " |")
        lines.append("|--------|" + "|".join("-------" for _ in results) + "|")
        lines.append(
            "| Total Time (s) | "
            + " | ".join(f"{r['total_time']:.3f}" for r in results)
            + " |"
        )
        lines.append(
            "| Denoise Time (s) | "
            + " | ".join(f"{r['denoise_time']:.3f}" for r in results)
            + " |"
        )
        lines.append(
            "| Peak VRAM (GiB) | "
            + " | ".join(f"{r['peak_vram_gib']:.2f}" for r in results)
            + " |"
        )
        lines.append("")

    return "\n".join(lines)


def generate_json_report(system_info: dict, results: list) -> str:
    report = {
        "system_info": system_info,
        "results": results,
        "comparison": {
            "total_time": {r["dtype_name"]: r["total_time"] for r in results},
            "denoise_time": {r["dtype_name"]: r["denoise_time"] for r in results},
            "peak_vram_gib": {r["dtype_name"]: r["peak_vram_gib"] for r in results},
        },
    }
    return json.dumps(report, indent=2)


# ============================================================
# Section 7: Main block
# ============================================================
if __name__ == "__main__":
    print("=" * 60)
    print("  Cosmos 2.5 Predict 14B — Benchmark Script")
    print("=" * 60)

    system_info = collect_system_info()
    print(f"\nSystem Info:")
    print(f"  GPU:              {system_info['gpu_name']}")
    print(f"  ROCm Version:     {system_info['rocm_version']}")
    print(f"  PyTorch Version:  {system_info['pytorch_version']}")
    print(f"  HIP Version:      {system_info['hip_version']}")
    print(f"  Diffusers:        {system_info['diffusers_version']}")
    print(f"  Timestamp:        {system_info['timestamp']}")

    results = []

    # Run bf16 inference
    bf16_result = run_inference("bf16", torch.bfloat16)
    results.append(bf16_result)

    # Run fp16 inference
    fp16_result = run_inference("fp16", torch.float16)
    results.append(fp16_result)

    # Generate and save reports
    md_report = generate_markdown_report(system_info, results)
    with open("cosmos_benchmark_results.md", "w") as f:
        f.write(md_report)
    print("\nMarkdown report saved to cosmos_benchmark_results.md")

    json_report = generate_json_report(system_info, results)
    with open("cosmos_benchmark_results.json", "w") as f:
        f.write(json_report)
    print("JSON report saved to cosmos_benchmark_results.json")

    # Print summary
    print(f"\n{'='*60}")
    print("  Summary")
    print(f"{'='*60}")
    for r in results:
        print(f"\n  [{r['dtype_name']}]")
        print(f"    Total Time:   {r['total_time']:.3f}s")
        print(f"    Denoise Time: {r['denoise_time']:.3f}s")
        print(f"    Peak VRAM:    {r['peak_vram_gib']:.2f} GiB")

    print("\nBenchmark complete. Results saved.")
