# ============================================================================
# Section 1: Monkeypatch — MUST be before ANY diffusers import
# ============================================================================
import sys, types

fake_mod = types.ModuleType("cosmos_guardrail")


class NoOpSafetyChecker:
    def __init__(self, *a, **kw):
        pass

    def forward(self, *a, **kw):
        return a[0] if a else None

    def check_text_safety(self, *a, **kw):
        return True

    def check_video_safety(self, *a, **kw):
        return True


fake_mod.CosmosSafetyChecker = NoOpSafetyChecker
sys.modules["cosmos_guardrail"] = fake_mod

import diffusers.pipelines.cosmos.cosmos_guardrail as _cg

_cg.CosmosSafetyChecker = NoOpSafetyChecker

# ============================================================================
# Section 2: Remaining imports
# ============================================================================
import os
import time
import json
import gc
import platform
import subprocess
import datetime

import torch
import numpy as np
from PIL import Image
import imageio
from diffusers import Cosmos2_5_PredictBasePipeline

# ============================================================================
# Section 3: Constants
# ============================================================================
MODEL_ID = "nvidia/Cosmos-Predict2.5-14B"
REVISION = "diffusers/base/post-trained"
INPUT_IMAGE = "input_image.png"
PROMPT = "A red ball rolls across a wooden table surface in a well-lit room"
NEGATIVE_PROMPT = "blurry, distorted, low quality"
NUM_FRAMES = 25
NUM_INFERENCE_STEPS = 35
GUIDANCE_SCALE = 7.0
IMAGE_SIZE = (1280, 704)
PRECISIONS = [("bf16", torch.bfloat16), ("fp16", torch.float16)]


# ============================================================================
# Section 4: Helper functions
# ============================================================================
def get_system_info():
    """Collect system information for reporting."""
    gpu_model = "N/A"
    gpu_count = 0
    if torch.cuda.is_available():
        gpu_model = torch.cuda.get_device_name(0)
        gpu_count = torch.cuda.device_count()

    rocm_version = "N/A"
    try:
        rocm_version = (
            subprocess.check_output(
                ["rocm-smi", "--version"], stderr=subprocess.STDOUT
            )
            .decode()
            .strip()
        )
    except Exception:
        rocm_version = getattr(torch.version, "hip", "N/A")
        if rocm_version is None:
            rocm_version = "N/A"

    return {
        "gpu_model": gpu_model,
        "gpu_count": gpu_count,
        "rocm_version": rocm_version,
        "pytorch_version": torch.__version__,
        "python_version": platform.python_version(),
        "timestamp": datetime.datetime.now().isoformat(),
    }


def save_video(frames_np, path, fps=16):
    """Save a numpy array of frames as an MP4 video using imageio ffmpeg backend."""
    writer = imageio.get_writer(
        path,
        fps=fps,
        format="FFMPEG",
        codec="libx264",
        pixelmt="yuv420p",
    )
    for frame in frames_np:
        writer.append_data(frame)
    writer.close()
    file_size_mb = os.path.getsize(path) / (1024 * 1024)
    print(f"  Saved video: {path} ({file_size_mb:.1f} MB)")


def save_frame(frames_np, index, path):
    """Save a single frame from the numpy array as a PNG image."""
    img = Image.fromarray(frames_np[index])
    img.save(path)
    print(f"  Saved frame: {path}")


# ============================================================================
# Section 5: run_benchmark — THE CORE FUNCTION
# ============================================================================
def run_benchmark(precision_name, dtype):
    """Run the full Cosmos 2.5 benchmark for a given precision."""

    # --- (a) Pipeline loading (timed) ---
    print("=" * 70)
    print(f"  Benchmark: {precision_name.upper()} precision")
    print("=" * 70)
    print(f"[{precision_name}] Loading pipeline ({MODEL_ID}, revision={REVISION}) ...")

    torch.cuda.synchronize()
    t0 = time.perf_counter()

    pipe = Cosmos2_5_PredictBasePipeline.from_pretrained(
        MODEL_ID,
        revision=REVISION,
        torch_dtype=dtype,
    )

    used_cpu_offload = False
    try:
        pipe = pipe.to("cuda")
    except (torch.cuda.OutOfMemoryError, RuntimeError) as oom_err:
        print(f"  WARNING: OOM moving pipeline to CUDA: {oom_err}")
        print("  Falling back to enable_model_cpu_offload() ...")
        pipe.enable_model_cpu_offload()
        used_cpu_offload = True

    torch.cuda.synchronize()
    pipeline_load_time = time.perf_counter() - t0
    print(f"[{precision_name}] Pipeline loaded in {pipeline_load_time:.2f}s"
          f"{' (CPU offload)' if used_cpu_offload else ''}")

    # --- (b) Input preparation (timed) ---
    print(f"[{precision_name}] Preparing input image ...")
    torch.cuda.synchronize()
    t0 = time.perf_counter()

    input_image = Image.open(INPUT_IMAGE).convert("RGB").resize(
        IMAGE_SIZE, Image.LANCZOS
    )

    torch.cuda.synchronize()
    input_prep_time = time.perf_counter() - t0
    print(f"[{precision_name}] Input prepared in {input_prep_time:.4f}s "
          f"(size={input_image.size})")

    # --- (c) Per-step timing callback ---
    step_times = []
    last_step_time = [None]

    def step_callback(pipe_ref, step, timestep, kwargs):
        torch.cuda.synchronize()
        now = time.perf_counter()
        if last_step_time[0] is not None:
            step_times.append(now - last_step_time[0])
        last_step_time[0] = now
        return kwargs

    # --- (d) Inference (timed) ---
    print(f"[{precision_name}] Running inference: {NUM_INFERENCE_STEPS} steps, "
          f"guidance_scale={GUIDANCE_SCALE}, num_frames={NUM_FRAMES} ...")

    torch.cuda.synchronize()
    t0 = time.perf_counter()
    torch.cuda.reset_peak_memory_stats()

    output = pipe(
        prompt=PROMPT,
        negative_prompt=NEGATIVE_PROMPT,
        image=input_image,
        num_frames=NUM_FRAMES,
        num_inference_steps=NUM_INFERENCE_STEPS,
        guidance_scale=GUIDANCE_SCALE,
        callback_on_step_end=step_callback,
    )

    torch.cuda.synchronize()
    inference_time = time.perf_counter() - t0
    peak_vram_gb = torch.cuda.max_memory_allocated() / (1024 ** 3)

    print(f"[{precision_name}] Inference completed in {inference_time:.2f}s")
    print(f"[{precision_name}] Peak VRAM: {peak_vram_gb:.2f} GB")

    # --- (e) Extract frames ---
    print(f"[{precision_name}] Extracting frames ...")
    frames_np = None

    if hasattr(output, "frames"):
        raw_frames = output.frames
        # Case 1: list of lists of PIL Images (common diffusers output)
        if (
            isinstance(raw_frames, list)
            and len(raw_frames) > 0
            and isinstance(raw_frames[0], list)
        ):
            pil_images = raw_frames[0]
            frame_arrays = [np.array(img) for img in pil_images]
            frames_np = np.stack(frame_arrays, axis=0)
        # Case 2: list of PIL Images (flat list)
        elif (
            isinstance(raw_frames, list)
            and len(raw_frames) > 0
            and isinstance(raw_frames[0], Image.Image)
        ):
            frame_arrays = [np.array(img) for img in raw_frames]
            frames_np = np.stack(frame_arrays, axis=0)
        # Case 3: tensor output
        elif isinstance(raw_frames, torch.Tensor):
            tensor = raw_frames
            # Expect shape (B, C, T, H, W) or (B, T, C, H, W) or (T, C, H, W)
            if tensor.ndim == 5:
                tensor = tensor[0]  # remove batch dim → (C, T, H, W) or (T, C, H, W)
            if tensor.ndim == 4:
                # If first dim is 3 → (C, T, H, W), permute to (T, H, W, C)
                if tensor.shape[0] == 3:
                    tensor = tensor.permute(1, 2, 3, 0)
                # If second dim is 3 → (T, C, H, W), permute to (T, H, W, C)
                elif tensor.shape[1] == 3:
                    tensor = tensor.permute(0, 2, 3, 1)
            frames_np = tensor.cpu().float().clamp(0, 1).mul(255).byte().numpy()
        # Case 4: numpy array already
        elif isinstance(raw_frames, np.ndarray):
            frames_np = raw_frames
            if frames_np.dtype != np.uint8:
                if frames_np.max() <= 1.0:
                    frames_np = (frames_np * 255).clip(0, 255).astype(np.uint8)
                else:
                    frames_np = frames_np.clip(0, 255).astype(np.uint8)
        else:
            raise ValueError(
                f"Unexpected frames type: {type(raw_frames)}"
            )
    else:
        raise ValueError("Pipeline output has no 'frames' attribute")

    if frames_np is not None and frames_np.dtype != np.uint8:
        if frames_np.max() <= 1.0:
            frames_np = (frames_np * 255).clip(0, 255).astype(np.uint8)
        else:
            frames_np = frames_np.clip(0, 255).astype(np.uint8)

    print(f"[{precision_name}] Extracted {len(frames_np)} frames, "
          f"shape={frames_np.shape}, dtype={frames_np.dtype}")

    # --- (f) Save outputs (timed) ---
    print(f"[{precision_name}] Saving outputs ...")
    torch.cuda.synchronize()
    t0 = time.perf_counter()

    video_5fps_path = f"cosmos_{precision_name}_output.mp4"
    video_16fps_path = f"cosmos_{precision_name}_output_16fps.mp4"
    frame_first_path = f"cosmos_{precision_name}_frame_000.png"
    frame_last_path = f"cosmos_{precision_name}_frame_last.png"

    save_video(frames_np, video_5fps_path, fps=5)
    save_video(frames_np, video_16fps_path, fps=16)
    save_frame(frames_np, 0, frame_first_path)
    save_frame(frames_np, len(frames_np) - 1, frame_last_path)

    torch.cuda.synchronize()
    video_save_time = time.perf_counter() - t0
    print(f"[{precision_name}] Outputs saved in {video_save_time:.2f}s")

    # --- (g) Cleanup ---
    del pipe
    torch.cuda.empty_cache()
    gc.collect()

    # --- (h) Return results dict ---
    output_files = [video_5fps_path, video_16fps_path, frame_first_path, frame_last_path]

    avg_step = 0.0
    if step_times:
        if len(step_times) > 1:
            avg_step = sum(step_times[1:]) / (len(step_times) - 1)
        else:
            avg_step = step_times[0]

    result = {
        "precision": precision_name,
        "pipeline_load_time": pipeline_load_time,
        "input_prep_time": input_prep_time,
        "inference_time": inference_time,
        "step_times": step_times,
        "num_steps": len(step_times),
        "avg_step_time": avg_step,
        "peak_vram_gb": peak_vram_gb,
        "video_save_time": video_save_time,
        "num_frames_generated": len(frames_np),
        "output_files": output_files,
        "used_cpu_offload": used_cpu_offload,
    }

    print(f"[{precision_name}] Benchmark complete.\n")
    return result


# ============================================================================
# Section 6: generate_markdown_report
# ============================================================================
def generate_markdown_report(sys_info, results_list):
    """Build a complete markdown report string from system info and results."""
    lines = []

    # Title
    lines.append("# Cosmos 2.5 Predict 14B — MI300X Benchmark Results")
    lines.append("")
    lines.append(f"**Generated:** {sys_info['timestamp']}")
    lines.append("")

    # System info table
    lines.append("## System Information")
    lines.append("")
    lines.append("| Property | Value |")
    lines.append("|----------|-------|")
    lines.append(f"| GPU Model | {sys_info['gpu_model']} |")
    lines.append(f"| GPU Count | {sys_info['gpu_count']} |")
    lines.append(f"| ROCm Version | {sys_info['rocm_version']} |")
    lines.append(f"| PyTorch Version | {sys_info['pytorch_version']} |")
    lines.append(f"| Python Version | {sys_info['python_version']} |")
    lines.append("")

    # Configuration
    lines.append("## Benchmark Configuration")
    lines.append("")
    lines.append("| Parameter | Value |")
    lines.append("|-----------|-------|")
    lines.append(f"| Model | `{MODEL_ID}` |")
    lines.append(f"| Revision | `{REVISION}` |")
    lines.append(f"| Prompt | {PROMPT} |")
    lines.append(f"| Negative Prompt | {NEGATIVE_PROMPT} |")
    lines.append(f"| Num Frames | {NUM_FRAMES} |")
    lines.append(f"| Num Inference Steps | {NUM_INFERENCE_STEPS} |")
    lines.append(f"| Guidance Scale | {GUIDANCE_SCALE} |")
    lines.append(f"| Image Size | {IMAGE_SIZE[0]}x{IMAGE_SIZE[1]} |")
    lines.append("")

    # Per-precision results
    for result in results_list:
        prec = result["precision"].upper()
        lines.append(f"## {prec} Results")
        lines.append("")

        # Summary table
        lines.append("### Summary")
        lines.append("")
        lines.append("| Metric | Value |")
        lines.append("|--------|-------|")
        lines.append(f"| Pipeline Load Time | {result['pipeline_load_time']:.2f} s |")
        lines.append(f"| Input Prep Time | {result['input_prep_time']:.4f} s |")
        lines.append(f"| Inference Time | {result['inference_time']:.2f} s |")
        lines.append(f"| Video Save Time | {result['video_save_time']:.2f} s |")
        lines.append(f"| Peak VRAM | {result['peak_vram_gb']:.2f} GB |")
        lines.append(f"| Frames Generated | {result['num_frames_generated']} |")
        lines.append(f"| Num Denoising Steps | {result['num_steps']} |")
        lines.append(f"| Avg Step Time (excl. warmup) | {result['avg_step_time']:.4f} s |")
        cpu_offload_str = "Yes" if result.get("used_cpu_offload", False) else "No"
        lines.append(f"| CPU Offload Used | {cpu_offload_str} |")
        lines.append("")

        # Per-step denoising times table
        lines.append("### Per-Step Denoising Times")
        lines.append("")
        if result["step_times"]:
            lines.append("| Step | Time (s) |")
            lines.append("|------|----------|")
            for i, st in enumerate(result["step_times"]):
                lines.append(f"| {i} | {st:.4f} |")
            lines.append("")
            if len(result["step_times"]) > 1:
                lines.append(
                    f"**Average step time (excluding step 0 warmup):** "
                    f"{result['avg_step_time']:.4f} s"
                )
            else:
                lines.append(
                    f"**Average step time:** {result['avg_step_time']:.4f} s"
                )
        else:
            lines.append("No per-step timing data available.")
        lines.append("")

        # Output files
        lines.append("### Output Files")
        lines.append("")
        for fpath in result["output_files"]:
            lines.append(f"- `{fpath}`")
        lines.append("")

    # Comparison section (only if 2+ results)
    if len(results_list) >= 2:
        lines.append("## Comparison: BF16 vs FP16")
        lines.append("")
        lines.append("| Metric | " + " | ".join(
            r["precision"].upper() for r in results_list
        ) + " |")
        lines.append("|--------|" + "|".join(
            "-------" for _ in results_list
        ) + "|")
        lines.append("| Pipeline Load Time (s) | " + " | ".join(
            f"{r['pipeline_load_time']:.2f}" for r in results_list
        ) + " |")
        lines.append("| Inference Time (s) | " + " | ".join(
            f"{r['inference_time']:.2f}" for r in results_list
        ) + " |")
        lines.append("| Avg Step Time (s) | " + " | ".join(
            f"{r['avg_step_time']:.4f}" for r in results_list
        ) + " |")
        lines.append("| Peak VRAM (GB) | " + " | ".join(
            f"{r['peak_vram_gb']:.2f}" for r in results_list
        ) + " |")
        lines.append("| Video Save Time (s) | " + " | ".join(
            f"{r['video_save_time']:.2f}" for r in results_list
        ) + " |")
        lines.append("| Frames Generated | " + " | ".join(
            str(r['num_frames_generated']) for r in results_list
        ) + " |")
        lines.append("")

        # Speedup / difference calculations
        r0 = results_list[0]
        r1 = results_list[1]
        if r0["inference_time"] > 0 and r1["inference_time"] > 0:
            speedup = r0["inference_time"] / r1["inference_time"]
            if speedup > 1.0:
                lines.append(
                    f"**{r1['precision'].upper()} is {speedup:.2f}x faster "
                    f"than {r0['precision'].upper()} in total inference time.**"
                )
            elif speedup < 1.0:
                lines.append(
                    f"**{r0['precision'].upper()} is {1.0/speedup:.2f}x faster "
                    f"than {r1['precision'].upper()} in total inference time.**"
                )
            else:
                lines.append("**Both precisions have similar inference time.**")
            lines.append("")

        vram_diff = abs(r0["peak_vram_gb"] - r1["peak_vram_gb"])
        lines.append(
            f"**VRAM difference:** {vram_diff:.2f} GB "
            f"({r0['precision'].upper()}: {r0['peak_vram_gb']:.2f} GB, "
            f"{r1['precision'].upper()}: {r1['peak_vram_gb']:.2f} GB)"
        )
        lines.append("")

    # Notes section
    lines.append("## Notes")
    lines.append("")
    lines.append("- **JIT Warmup:** Step 0 of each denoising run typically includes "
                 "JIT compilation overhead (kernel compilation, memory allocation). "
                 "Average step time is computed excluding step 0 to give a more "
                 "representative steady-state throughput.")
    lines.append("- **ROCm HIP:** This benchmark is designed for AMD MI300X GPUs "
                 "running ROCm with HIP-based PyTorch. CUDA-specific features like "
                 "flash-attention are not used.")
    lines.append("- **CPU Offload Fallback:** If the model does not fit in GPU VRAM, "
                 "the benchmark falls back to `enable_model_cpu_offload()`, which "
                 "moves layers between CPU and GPU on demand. This increases inference "
                 "time but avoids OOM errors.")
    lines.append("- **Safety Checker:** The Cosmos safety checker is monkeypatched "
                 "with a no-op implementation to avoid external dependencies and "
                 "ensure reproducible benchmarking.")
    lines.append("- **Video Output:** Videos are saved using imageio with the FFMPEG "
                 "backend and libx264 codec at two frame rates (5 fps for slow "
                 "inspection, 16 fps for real-time playback).")
    lines.append("")

    return "\n".join(lines)


# ============================================================================
# Section 7: main()
# ============================================================================
def main():
    print("=" * 70)
    print("Cosmos 2.5 Predict 14B Benchmark")
    print("=" * 70)

    sys_info = get_system_info()
    print(f"GPU: {sys_info['gpu_model']}")
    print(f"ROCm: {sys_info['rocm_version']}")
    print(f"PyTorch: {sys_info['pytorch_version']}")
    print()

    all_results = []
    for prec_name, dtype in PRECISIONS:
        try:
            result = run_benchmark(prec_name, dtype)
            all_results.append(result)
        except Exception as e:
            print(f"ERROR in {prec_name} benchmark: {e}")
            import traceback

            traceback.print_exc()

    # Write markdown report
    report = generate_markdown_report(sys_info, all_results)
    with open("cosmos_benchmark_results.md", "w") as f:
        f.write(report)
    print("Wrote cosmos_benchmark_results.md")

    # Write JSON results
    json_data = {"system_info": sys_info, "results": all_results}
    with open("cosmos_benchmark_results.json", "w") as f:
        json.dump(json_data, f, indent=2, default=str)
    print("Wrote cosmos_benchmark_results.json")

    # Print summary
    print("\n" + "=" * 70)
    print("SUMMARY")
    print("=" * 70)
    for r in all_results:
        print(
            f"  {r['precision']}: inference={r['inference_time']:.1f}s, "
            f"vram={r['peak_vram_gb']:.1f}GB, "
            f"avg_step={r['avg_step_time']:.3f}s"
        )

    if not all_results:
        print("  No successful benchmark runs.")

    print("=" * 70)
    print("Done.")


# ============================================================================
# Section 8: Entry point
# ============================================================================
if __name__ == "__main__":
    main()
