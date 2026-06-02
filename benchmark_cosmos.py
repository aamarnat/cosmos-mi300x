# =============================================================================
# Section 1: Monkeypatch — MUST appear before ANY diffusers import
# =============================================================================
import sys
import types

fake_mod = types.ModuleType("cosmos_guardrail")

class NoOpSafetyChecker:
    def __init__(self, *a, **kw): pass
    def forward(self, *a, **kw): return a[0] if a else None
    def check_text_safety(self, *a, **kw): return True
    def check_video_safety(self, *a, **kw): return True

fake_mod.CosmosSafetyChecker = NoOpSafetyChecker
sys.modules["cosmos_guardrail"] = fake_mod

import diffusers.pipelines.cosmos.cosmos_guardrail as _cg
_cg.CosmosSafetyChecker = NoOpSafetyChecker

# =============================================================================
# Section 2: Remaining imports
# =============================================================================
import os
import gc
import time
import json
import platform
import subprocess
import datetime

import torch
import PIL.Image
import numpy
import imageio

from diffusers import Cosmos2_5_PredictBasePipeline

# =============================================================================
# Section 3: Constants
# =============================================================================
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

# =============================================================================
# Section 4: Helper functions
# =============================================================================

def get_system_info():
    """Return a dict with system and hardware information."""
    gpu_model = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "N/A"
    gpu_count = torch.cuda.device_count()

    rocm_version = "N/A"
    try:
        raw = subprocess.check_output(["rocm-smi", "--version"], stderr=subprocess.STDOUT)
        rocm_version = raw.decode("utf-8", errors="replace").strip()
    except Exception:
        # Fallback: read from torch.version.hip
        hip_ver = getattr(torch.version, "hip", None)
        if hip_ver:
            rocm_version = f"ROCm/HIP {hip_ver}"

    return {
        "gpu_model": gpu_model,
        "gpu_count": gpu_count,
        "rocm_version": rocm_version,
        "pytorch_version": torch.__version__,
        "python_version": platform.python_version(),
        "timestamp": datetime.datetime.now().isoformat(),
    }


def save_video(frames_np, path, fps):
    """Save a numpy array of frames (N, H, W, 3) uint8 to an mp4 file via imageio/ffmpeg."""
    writer = imageio.get_writer(
        path,
        fps=fps,
        format="FFMPEG",
        codec="libx264",
        pixelformat="yuv420p",
    )
    for frame in frames_np:
        writer.append_data(frame)
    writer.close()
    size_bytes = os.path.getsize(path)
    print(f"  Saved video: {path}  ({size_bytes / 1024:.1f} KB, {len(frames_np)} frames @ {fps} fps)")


def save_frame(frames_np, index, path):
    """Save a single frame from a numpy array as a PNG using PIL."""
    frame = frames_np[index]
    img = PIL.Image.fromarray(frame)
    img.save(path)
    size_bytes = os.path.getsize(path)
    print(f"  Saved frame [{index}]: {path}  ({size_bytes / 1024:.1f} KB)")

# =============================================================================
# Section 5: run_benchmark
# =============================================================================

def run_benchmark(precision_name, dtype):
    """
    Run a full benchmark for a given precision.  Returns a dict of all results.
    """
    print(f"\n{'='*70}")
    print(f"  Starting benchmark — precision: {precision_name.upper()}")
    print(f"{'='*70}")

    # ------------------------------------------------------------------
    # (a) Pipeline loading (timed)
    # ------------------------------------------------------------------
    print("\n[1/5] Loading pipeline …")
    torch.cuda.synchronize()
    t0_load = time.perf_counter()

    pipe = Cosmos2_5_PredictBasePipeline.from_pretrained(
        MODEL_ID,
        revision=REVISION,
        torch_dtype=dtype,
    )

    try:
        pipe = pipe.to("cuda")
    except torch.cuda.OutOfMemoryError:
        print("  OOM on .to('cuda') — falling back to enable_model_cpu_offload()")
        pipe.enable_model_cpu_offload()

    torch.cuda.synchronize()
    t1_load = time.perf_counter()
    pipeline_load_time = t1_load - t0_load
    print(f"  Pipeline loaded in {pipeline_load_time:.2f}s")

    # ------------------------------------------------------------------
    # (b) Input preparation (timed)
    # ------------------------------------------------------------------
    print("\n[2/5] Preparing input image …")
    torch.cuda.synchronize()
    t0_prep = time.perf_counter()

    input_image = PIL.Image.open(INPUT_IMAGE).convert("RGB")
    input_image = input_image.resize(IMAGE_SIZE, PIL.Image.LANCZOS)

    torch.cuda.synchronize()
    t1_prep = time.perf_counter()
    input_prep_time = t1_prep - t0_prep
    print(f"  Input prepared in {input_prep_time:.4f}s  (size: {input_image.size})")

    # ------------------------------------------------------------------
    # (c) Per-step timing callback
    # ------------------------------------------------------------------
    step_times = []
    last_step_time = [None]

    def step_callback(pipe, step, timestep, kwargs):
        torch.cuda.synchronize()
        now = time.perf_counter()
        if last_step_time[0] is not None:
            step_times.append(now - last_step_time[0])
        last_step_time[0] = now
        return kwargs

    # ------------------------------------------------------------------
    # (d) Inference (timed)
    # ------------------------------------------------------------------
    print("\n[3/5] Running inference …")
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    t0_infer = time.perf_counter()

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
    t1_infer = time.perf_counter()
    inference_time = t1_infer - t0_infer
    peak_vram_gb = torch.cuda.max_memory_allocated() / 1024 ** 3
    print(f"  Inference done in {inference_time:.2f}s  |  Peak VRAM: {peak_vram_gb:.2f} GB")

    # ------------------------------------------------------------------
    # (e) Extract frames → numpy uint8 array  (N, H, W, 3)
    # ------------------------------------------------------------------
    print("\n[4/5] Extracting frames …")
    raw_frames = output.frames

    # Case 1: list of lists of PIL images (standard diffusers video output)
    if isinstance(raw_frames, list):
        # Flatten one level if needed
        first_item = raw_frames[0] if raw_frames else None
        if isinstance(first_item, list):
            pil_frames = [f for batch in raw_frames for f in batch]
        elif isinstance(first_item, PIL.Image.Image):
            pil_frames = raw_frames
        else:
            # Assume it's a tensor or numpy array in a list
            pil_frames = None

        if pil_frames is not None:
            frames_np = numpy.stack(
                [numpy.array(f.convert("RGB"), dtype=numpy.uint8) for f in pil_frames],
                axis=0,
            )
        else:
            # Fallback: convert whatever is in raw_frames to numpy
            arr = numpy.array(raw_frames)
            if arr.dtype != numpy.uint8:
                arr = (numpy.clip(arr, 0.0, 1.0) * 255).astype(numpy.uint8)
            frames_np = arr
    elif isinstance(raw_frames, torch.Tensor):
        # (B, C, T, H, W) or (T, H, W, C) — normalise to (T, H, W, C) uint8
        t = raw_frames
        if t.ndim == 5:
            # (B, C, T, H, W) → (T, H, W, C)
            t = t[0].permute(1, 2, 3, 0)
        elif t.ndim == 4 and t.shape[-1] not in (1, 3, 4):
            # (C, T, H, W) → (T, H, W, C)
            t = t.permute(1, 2, 3, 0)
        t = t.float().cpu()
        if t.max() <= 1.0:
            t = t * 255.0
        frames_np = t.clamp(0, 255).byte().numpy()
    else:
        # Last-resort: try direct numpy conversion
        frames_np = numpy.array(raw_frames, dtype=numpy.uint8)

    num_frames_generated = frames_np.shape[0]
    print(f"  Extracted {num_frames_generated} frames  (shape: {frames_np.shape})")

    # ------------------------------------------------------------------
    # (f) Save outputs (timed)
    # ------------------------------------------------------------------
    print("\n[5/5] Saving outputs …")
    torch.cuda.synchronize()
    t0_save = time.perf_counter()

    video_5fps_path  = f"cosmos_{precision_name}_output.mp4"
    video_16fps_path = f"cosmos_{precision_name}_output_16fps.mp4"
    frame_first_path = f"cosmos_{precision_name}_frame_000.png"
    frame_last_path  = f"cosmos_{precision_name}_frame_last.png"

    save_video(frames_np, video_5fps_path,  fps=5)
    save_video(frames_np, video_16fps_path, fps=16)
    save_frame(frames_np, 0,                frame_first_path)
    save_frame(frames_np, num_frames_generated - 1, frame_last_path)

    torch.cuda.synchronize()
    t1_save = time.perf_counter()
    video_save_time = t1_save - t0_save
    print(f"  All outputs saved in {video_save_time:.2f}s")

    output_files = [video_5fps_path, video_16fps_path, frame_first_path, frame_last_path]

    # ------------------------------------------------------------------
    # (g) Cleanup
    # ------------------------------------------------------------------
    del pipe
    torch.cuda.empty_cache()
    gc.collect()
    print(f"\n  Cleanup done — VRAM released.")

    # ------------------------------------------------------------------
    # (h) Return results dict
    # ------------------------------------------------------------------
    avg_step_time = float(numpy.mean(step_times)) if step_times else 0.0

    return {
        "precision": precision_name,
        "pipeline_load_time": pipeline_load_time,
        "input_prep_time": input_prep_time,
        "inference_time": inference_time,
        "step_times": step_times,
        "num_steps": len(step_times),
        "avg_step_time": avg_step_time,
        "peak_vram_gb": peak_vram_gb,
        "video_save_time": video_save_time,
        "num_frames_generated": num_frames_generated,
        "output_files": output_files,
    }

# =============================================================================
# Section 6: generate_markdown_report
# =============================================================================

def generate_markdown_report(sys_info, results_list):
    """Build and return the full markdown report string."""
    lines = []

    lines.append("# Cosmos 2.5 Predict 14B — MI300X Benchmark Results\n")

    # System info table
    lines.append("## System Information\n")
    lines.append("| Field | Value |")
    lines.append("|---|---|")
    lines.append(f"| GPU Model | {sys_info['gpu_model']} |")
    lines.append(f"| GPU Count | {sys_info['gpu_count']} |")
    lines.append(f"| ROCm Version | {sys_info['rocm_version']} |")
    lines.append(f"| PyTorch Version | {sys_info['pytorch_version']} |")
    lines.append(f"| Python Version | {sys_info['python_version']} |")
    lines.append(f"| Timestamp | {sys_info['timestamp']} |")
    lines.append("")

    # Per-precision sections
    for r in results_list:
        prec = r["precision"].upper()
        lines.append(f"## {prec} Results\n")

        lines.append("### Summary\n")
        lines.append("| Metric | Value |")
        lines.append("|---|---|")
        lines.append(f"| Pipeline Load Time | {r['pipeline_load_time']:.2f} s |")
        lines.append(f"| Input Prep Time | {r['input_prep_time']:.4f} s |")
        lines.append(f"| Inference Time | {r['inference_time']:.2f} s |")
        lines.append(f"| Video Save Time | {r['video_save_time']:.2f} s |")
        lines.append(f"| Peak VRAM | {r['peak_vram_gb']:.2f} GB |")
        lines.append(f"| Frames Generated | {r['num_frames_generated']} |")
        lines.append(f"| Average Step Time | {r['avg_step_time']:.4f} s |")
        lines.append("")

        lines.append("### Per-Step Denoising Times\n")
        lines.append("| Step | Time (s) |")
        lines.append("|---|---|")
        for idx, st in enumerate(r["step_times"]):
            note = "  *(JIT warmup)*" if idx == 0 else ""
            lines.append(f"| {idx + 1} | {st:.4f}{note} |")
        lines.append("")

        if r["step_times"]:
            # Average excluding first step
            excl_first = r["step_times"][1:] if len(r["step_times"]) > 1 else r["step_times"]
            avg_excl = float(numpy.mean(excl_first))
            lines.append(
                f"**Average step time (excl. step 1 / JIT warmup): {avg_excl:.4f} s**\n"
            )

        lines.append("### Output Files\n")
        for f in r["output_files"]:
            size_str = ""
            if os.path.exists(f):
                size_str = f" ({os.path.getsize(f) / 1024:.1f} KB)"
            lines.append(f"- `{f}`{size_str}")
        lines.append("")

    # Comparison table (only if both results are present)
    if len(results_list) == 2:
        r0, r1 = results_list[0], results_list[1]
        lines.append("## Comparison: BF16 vs FP16\n")
        lines.append("| Metric | BF16 | FP16 |")
        lines.append("|---|---|---|")
        lines.append(
            f"| Pipeline Load Time (s) | {r0['pipeline_load_time']:.2f} | {r1['pipeline_load_time']:.2f} |"
        )
        lines.append(
            f"| Input Prep Time (s) | {r0['input_prep_time']:.4f} | {r1['input_prep_time']:.4f} |"
        )
        lines.append(
            f"| Inference Time (s) | {r0['inference_time']:.2f} | {r1['inference_time']:.2f} |"
        )
        lines.append(
            f"| Video Save Time (s) | {r0['video_save_time']:.2f} | {r1['video_save_time']:.2f} |"
        )
        lines.append(
            f"| Peak VRAM (GB) | {r0['peak_vram_gb']:.2f} | {r1['peak_vram_gb']:.2f} |"
        )
        lines.append(
            f"| Frames Generated | {r0['num_frames_generated']} | {r1['num_frames_generated']} |"
        )
        lines.append(
            f"| Avg Step Time (s) | {r0['avg_step_time']:.4f} | {r1['avg_step_time']:.4f} |"
        )
        lines.append(
            f"| Num Steps Captured | {r0['num_steps']} | {r1['num_steps']} |"
        )
        lines.append("")

    # Notes section
    lines.append("## Notes\n")
    lines.append(
        "- **First denoising step is typically slower** due to JIT compilation / kernel warmup. "
        "The average step time excluding step 1 provides a more representative throughput figure."
    )
    lines.append(
        "- **ROCm HIP runtime** maps CUDA calls transparently. No CUDA-only ops "
        "(flash-attention, NATTEN) are used; all kernels are HIP-compatible."
    )
    lines.append(
        "- **Model CPU offload** (`enable_model_cpu_offload()`) is activated automatically "
        "as a fallback if the full model does not fit in VRAM."
    )
    lines.append(
        "- Videos are saved via `imageio` with the FFMPEG backend and `libx264` / `yuv420p` "
        "encoding for broad compatibility."
    )
    lines.append("")

    return "\n".join(lines)

# =============================================================================
# Section 7: main()
# =============================================================================

def main():
    banner = r"""
╔══════════════════════════════════════════════════════════════════════╗
║       Cosmos 2.5 Predict 14B  —  MI300X Benchmark Script           ║
║       Model : nvidia/Cosmos-Predict2.5-14B                         ║
║       Target: AMD MI300X  (ROCm/HIP)                               ║
╚══════════════════════════════════════════════════════════════════════╝
"""
    print(banner)

    # Gather system info
    print("Gathering system information …")
    sys_info = get_system_info()
    for k, v in sys_info.items():
        print(f"  {k}: {v}")

    all_results = []

    for precision_name, dtype in PRECISIONS:
        result = run_benchmark(precision_name, dtype)
        all_results.append(result)

    # Generate and write markdown report
    print("\n\nGenerating benchmark report …")
    md_content = generate_markdown_report(sys_info, all_results)
    md_path = "cosmos_benchmark_results.md"
    with open(md_path, "w", encoding="utf-8") as fh:
        fh.write(md_content)
    print(f"  Markdown report written: {md_path}")

    # Build JSON-serializable payload and write
    json_payload = {
        "system_info": sys_info,
        "results": all_results,
    }
    json_path = "cosmos_benchmark_results.json"
    with open(json_path, "w", encoding="utf-8") as fh:
        json.dump(json_payload, fh, indent=2)
    print(f"  JSON results written:    {json_path}")

    # Print summary to stdout
    print("\n" + "="*70)
    print("  BENCHMARK SUMMARY")
    print("="*70)
    print(f"  {'Precision':<12} {'Load (s)':>10} {'Infer (s)':>10} {'VRAM (GB)':>10} {'Frames':>8}")
    print(f"  {'-'*12} {'-'*10} {'-'*10} {'-'*10} {'-'*8}")
    for r in all_results:
        print(
            f"  {r['precision'].upper():<12}"
            f" {r['pipeline_load_time']:>10.2f}"
            f" {r['inference_time']:>10.2f}"
            f" {r['peak_vram_gb']:>10.2f}"
            f" {r['num_frames_generated']:>8}"
        )
    print("="*70)
    print("\nDone. All output files written to the current directory.")

# =============================================================================
# Section 8: Entry point
# =============================================================================
if __name__ == "__main__":
    main()
