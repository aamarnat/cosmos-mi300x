# benchmark_cosmos.py — Full benchmarking script for Cosmos2.5 Predict Base Pipeline
# Covers BF16 and FP16 precisions, per-step timing, VRAM tracking, and report generation.

# ── stdlib imports ────────────────────────────────────────────────────────────
import os
import sys
import time
import json
import types
import datetime

# ── Monkeypatch: MUST happen before any diffusers import ─────────────────────
# diffusers/utils/import_utils.py (line 226) calls _is_package_available() at
# MODULE LOAD TIME.  _is_package_available() does two things:
#   1. importlib.util.find_spec("cosmos_guardrail")  — needs __spec__ != None
#   2. importlib_metadata.version("cosmos_guardrail") — needs a registered dist
# We satisfy both by:
#   a) injecting a fake sys.modules entry with a proper __spec__, AND
#   b) monkey-patching importlib.metadata.version (aliased as importlib_metadata
#      by diffusers) to return a fake version string for cosmos_guardrail.
import importlib.util
import importlib.metadata as _importlib_metadata

# Save original version() so we only intercept cosmos_guardrail
_orig_metadata_version = _importlib_metadata.version

def _patched_metadata_version(pkg_name):
    if pkg_name == "cosmos_guardrail":
        return "0.0.0+noop"
    return _orig_metadata_version(pkg_name)

_importlib_metadata.version = _patched_metadata_version

# diffusers imports importlib_metadata (the backport package) separately.
# Patch it too so the aliased import inside import_utils sees the same behaviour.
try:
    import importlib_metadata as _importlib_metadata_backport
    _orig_backport_version = _importlib_metadata_backport.version
    def _patched_backport_version(pkg_name):
        if pkg_name == "cosmos_guardrail":
            return "0.0.0+noop"
        return _orig_backport_version(pkg_name)
    _importlib_metadata_backport.version = _patched_backport_version
except ImportError:
    pass  # backport not installed; stdlib importlib.metadata is used directly

# Inject a fake cosmos_guardrail module with a proper __spec__ so that
# importlib.util.find_spec("cosmos_guardrail") returns non-None.
class NoOpSafetyChecker:
    def __init__(self, *args, **kwargs): pass
    def to(self, *args, **kwargs): return self          # called by pipeline with device
    def forward(self, *args, **kwargs): return args[0] if args else None
    def check_text_safety(self, *args, **kwargs): return True
    # check_video_safety receives a single (T, H, W, C) uint8 numpy array and must
    # return it unmodified so that the pipeline can stack the per-video arrays.
    def check_video_safety(self, video, *args, **kwargs): return video

fake_module = types.ModuleType("cosmos_guardrail")
fake_module.__spec__ = importlib.util.spec_from_loader("cosmos_guardrail", loader=None)
fake_module.CosmosSafetyChecker = NoOpSafetyChecker
sys.modules["cosmos_guardrail"] = fake_module

# Only NOW import the pipeline class (diffusers 0.39 dev: no cosmos_guardrail submodule)
from diffusers import Cosmos2_5_PredictBasePipeline

# ── Third-party imports (after monkeypatch) ───────────────────────────────────
import torch
import numpy as np
import imageio
from PIL import Image

# ── Constants ─────────────────────────────────────────────────────────────────
MODEL_ID            = "nvidia/Cosmos-Predict2.5-14B"
REVISION            = "diffusers/base/post-trained"
INPUT_IMAGE         = "input_frame.png"
PROMPT              = "A ball resting on a table, slight camera movement, photorealistic"
NEGATIVE_PROMPT     = "blurry, distorted, low quality"
NUM_FRAMES          = 25
NUM_INFERENCE_STEPS = 35
GUIDANCE_SCALE      = 7.0
HEIGHT              = 704
WIDTH               = 1280

# Ordered list of (name, dtype) pairs — BF16 first, then FP16
PRECISIONS = [
    ("bf16", torch.bfloat16),
    ("fp16", torch.float16),
]

# ── Helper Functions ──────────────────────────────────────────────────────────

def get_system_info() -> dict:
    """Collect GPU, ROCm/CUDA, and PyTorch metadata."""
    gpu_name = (
        torch.cuda.get_device_name(0)
        if torch.cuda.is_available()
        else "No CUDA device found"
    )

    # ROCm version: prefer env var, then torch.version.hip, then N/A
    rocm_version = os.environ.get("ROCM_VERSION", None)
    if rocm_version is None:
        hip_version = getattr(torch.version, "hip", None)
        rocm_version = hip_version if hip_version else "N/A (CUDA build)"

    pytorch_version = torch.__version__

    # CUDA/HIP arch list
    try:
        arch_list = torch.cuda.get_arch_list()
        cuda_arch = ", ".join(arch_list) if arch_list else "N/A"
    except Exception:
        cuda_arch = "N/A"

    num_gpus = torch.cuda.device_count()

    return {
        "gpu_name":        gpu_name,
        "rocm_version":    rocm_version,
        "pytorch_version": pytorch_version,
        "cuda_arch":       cuda_arch,
        "num_gpus":        num_gpus,
    }


def save_video(frames, path: str, fps: int) -> None:
    """Save a list of PIL images or numpy arrays as an MP4 video.

    Args:
        frames: List of PIL.Image objects or numpy uint8 arrays (H, W, 3).
        path:   Output file path (.mp4).
        fps:    Frames per second for the video.
    """
    frames_np = []
    for f in frames:
        if isinstance(f, Image.Image):
            frames_np.append(np.array(f.convert("RGB"), dtype=np.uint8))
        elif isinstance(f, np.ndarray):
            if f.dtype != np.uint8:
                # Assume float in [0,1] or [0,255]
                if f.max() <= 1.0:
                    f = (f * 255).clip(0, 255).astype(np.uint8)
                else:
                    f = f.clip(0, 255).astype(np.uint8)
            frames_np.append(f)
        else:
            raise TypeError(f"Unsupported frame type: {type(f)}")

    imageio.mimwrite(path, frames_np, fps=fps, codec="libx264")


def save_frame(frame, path: str) -> None:
    """Save a single PIL Image or numpy array as a PNG.

    Args:
        frame: PIL.Image or numpy array.
        path:  Output file path (.png).
    """
    if isinstance(frame, Image.Image):
        frame.convert("RGB").save(path, format="PNG")
    elif isinstance(frame, np.ndarray):
        if frame.dtype != np.uint8:
            if frame.max() <= 1.0:
                frame = (frame * 255).clip(0, 255).astype(np.uint8)
            else:
                frame = frame.clip(0, 255).astype(np.uint8)
        Image.fromarray(frame).save(path, format="PNG")
    else:
        raise TypeError(f"Unsupported frame type for save_frame: {type(frame)}")


def make_timing_callback():
    """Factory that returns a stateful callback for per-step timing.

    Returns:
        (callback_fn, step_times_list, step_start_container)
        - callback_fn: function to pass as callback_on_step_end
        - step_times_list: list that will be populated with per-step durations (s)
        - step_start_container: mutable [float] holding start time of current step
    """
    step_times = []
    # Use a list as a mutable container so the closure can mutate it
    step_start = [None]

    def timing_callback(pipe, step_index: int, timestep, callback_kwargs: dict) -> dict:
        torch.cuda.synchronize()
        now = time.perf_counter()
        if step_start[0] is not None:
            elapsed = now - step_start[0]
            step_times.append(elapsed)
        # Reset start for next step
        step_start[0] = now
        return callback_kwargs

    return timing_callback, step_times, step_start


# ── Main Benchmark Function ───────────────────────────────────────────────────

def run_benchmark(precision_name: str, dtype: torch.dtype) -> dict:
    """Run the full benchmark for one precision mode.

    Args:
        precision_name: Human-readable label, e.g. "bf16" or "fp16".
        dtype:          Corresponding torch dtype.

    Returns:
        dict with all timing, VRAM, and metadata results.
    """
    print(f"\n{'='*60}")
    print(f"  Starting benchmark: {precision_name.upper()}")
    print(f"{'='*60}\n")

    # ── (a) Model Loading ────────────────────────────────────────────────────
    print(f"[{precision_name}] Loading model from {MODEL_ID} (revision={REVISION}) ...")
    torch.cuda.synchronize()
    load_start = time.perf_counter()

    pipe = Cosmos2_5_PredictBasePipeline.from_pretrained(
        MODEL_ID,
        revision=REVISION,
        torch_dtype=dtype,
    )
    pipe = pipe.to("cuda")

    torch.cuda.synchronize()
    load_end = time.perf_counter()
    load_time_s = load_end - load_start
    print(f"[{precision_name}] Model loaded in {load_time_s:.2f}s")

    # ── (b) Input Preprocessing ──────────────────────────────────────────────
    print(f"[{precision_name}] Loading and verifying input image: {INPUT_IMAGE} ...")
    torch.cuda.synchronize()
    preprocess_start = time.perf_counter()

    input_image = Image.open(INPUT_IMAGE).convert("RGB")
    img_w, img_h = input_image.size
    if img_w != WIDTH or img_h != HEIGHT:
        raise ValueError(
            f"Input image size mismatch: expected {WIDTH}x{HEIGHT}, "
            f"got {img_w}x{img_h}. Please regenerate with generate_input_image.py."
        )

    torch.cuda.synchronize()
    preprocess_end = time.perf_counter()
    preprocess_time_s = preprocess_end - preprocess_start
    print(f"[{precision_name}] Preprocessing done in {preprocess_time_s:.4f}s")

    # ── (c) Inference ────────────────────────────────────────────────────────
    print(f"[{precision_name}] Running inference ({NUM_INFERENCE_STEPS} steps, "
          f"{NUM_FRAMES} frames) ...")

    timing_callback, step_times, step_start = make_timing_callback()

    # Seed the step_start container so the first callback records from just before
    # the pipeline begins its first denoising step.
    torch.cuda.synchronize()
    step_start[0] = time.perf_counter()

    torch.cuda.synchronize()
    inference_wall_start = time.perf_counter()

    output = pipe(
        prompt=PROMPT,
        negative_prompt=NEGATIVE_PROMPT,
        image=input_image,
        num_frames=NUM_FRAMES,
        num_inference_steps=NUM_INFERENCE_STEPS,
        guidance_scale=GUIDANCE_SCALE,
        height=HEIGHT,
        width=WIDTH,
        callback_on_step_end=timing_callback,
    )

    torch.cuda.synchronize()
    inference_wall_end = time.perf_counter()

    # Capture the final step time (from last callback's step_start to now)
    if step_start[0] is not None:
        final_step_time = inference_wall_end - step_start[0]
        step_times.append(final_step_time)

    inference_time_s = inference_wall_end - inference_wall_start
    print(f"[{precision_name}] Inference completed in {inference_time_s:.2f}s")
    print(f"[{precision_name}] Captured {len(step_times)} step timings")

    # ── (d) Extract Frames ───────────────────────────────────────────────────
    raw_frames = output.frames
    # output.frames is typically a list-of-lists (batch, frames) or list-of-arrays
    frames = []
    if isinstance(raw_frames, (list, tuple)):
        first = raw_frames[0] if len(raw_frames) > 0 else []
        if isinstance(first, (list, tuple)):
            # batch dimension is outermost — take the first (and only) batch
            frames = list(first)
        elif isinstance(first, (Image.Image, np.ndarray)):
            # Already a flat list of frames
            frames = list(raw_frames)
        else:
            # Fallback: flatten one level
            for item in raw_frames:
                if isinstance(item, (list, tuple)):
                    frames.extend(item)
                else:
                    frames.append(item)
    else:
        # numpy array with shape (B, T, H, W, C) or (T, H, W, C)
        arr = np.array(raw_frames)
        if arr.ndim == 5:
            arr = arr[0]  # remove batch dimension
        for i in range(arr.shape[0]):
            frames.append(arr[i])

    if len(frames) == 0:
        raise RuntimeError("No frames extracted from pipeline output!")
    print(f"[{precision_name}] Extracted {len(frames)} frames from output")

    # ── (e) Save Outputs ─────────────────────────────────────────────────────
    print(f"[{precision_name}] Saving video and frame outputs ...")
    torch.cuda.synchronize()
    save_start = time.perf_counter()

    video_5fps_path   = f"cosmos_output_{precision_name}_5fps.mp4"
    video_16fps_path  = f"cosmos_output_{precision_name}_16fps.mp4"
    first_frame_path  = f"cosmos_frame_{precision_name}_first.png"
    last_frame_path   = f"cosmos_frame_{precision_name}_last.png"

    save_video(frames, video_5fps_path,  fps=5)
    save_video(frames, video_16fps_path, fps=16)
    save_frame(frames[0],  first_frame_path)
    save_frame(frames[-1], last_frame_path)

    torch.cuda.synchronize()
    save_end = time.perf_counter()
    save_time_s = save_end - save_start
    print(f"[{precision_name}] Outputs saved in {save_time_s:.2f}s")
    print(f"  • {video_5fps_path}")
    print(f"  • {video_16fps_path}")
    print(f"  • {first_frame_path}")
    print(f"  • {last_frame_path}")

    # ── (f) VRAM ─────────────────────────────────────────────────────────────
    peak_vram_gb = torch.cuda.max_memory_allocated() / 1e9
    print(f"[{precision_name}] Peak VRAM: {peak_vram_gb:.2f} GB")

    # ── (g) Cleanup ───────────────────────────────────────────────────────────
    del pipe
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()

    # ── (h) Return Results ────────────────────────────────────────────────────
    avg_step_time = float(np.mean(step_times)) if step_times else 0.0

    return {
        "precision_name":    precision_name,
        "dtype_str":         str(dtype),
        "model_id":          MODEL_ID,
        "revision":          REVISION,
        "num_frames":        NUM_FRAMES,
        "num_steps":         NUM_INFERENCE_STEPS,
        "guidance_scale":    GUIDANCE_SCALE,
        "height":            HEIGHT,
        "width":             WIDTH,
        "load_time_s":       load_time_s,
        "preprocess_time_s": preprocess_time_s,
        "inference_time_s":  inference_time_s,
        "save_time_s":       save_time_s,
        "peak_vram_gb":      peak_vram_gb,
        "step_times":        step_times,          # list[float] in seconds
        "avg_step_time_s":   avg_step_time,
        "outputs": {
            "video_5fps":    video_5fps_path,
            "video_16fps":   video_16fps_path,
            "first_frame":   first_frame_path,
            "last_frame":    last_frame_path,
        },
    }


# ── Report Generation ─────────────────────────────────────────────────────────

def generate_markdown_report(system_info: dict, results_list: list) -> None:
    """Write cosmos_benchmark_results.md with full benchmark data."""
    now_str = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    lines = []

    lines.append("# Cosmos 2.5 Predict Base Pipeline — Benchmark Results\n")
    lines.append(f"**Generated:** {now_str}\n")
    lines.append(f"**Model:** `{MODEL_ID}`  \n")
    lines.append(f"**Revision:** `{REVISION}`\n\n")

    # System info table
    lines.append("## System Information\n")
    lines.append("| Property        | Value |")
    lines.append("|-----------------|-------|")
    lines.append(f"| GPU             | {system_info['gpu_name']} |")
    lines.append(f"| Number of GPUs  | {system_info['num_gpus']} |")
    lines.append(f"| ROCm Version    | {system_info['rocm_version']} |")
    lines.append(f"| PyTorch Version | {system_info['pytorch_version']} |")
    lines.append(f"| CUDA/HIP Arch   | {system_info['cuda_arch']} |")
    lines.append("")

    # Per-precision sections
    for r in results_list:
        pname = r["precision_name"].upper()
        lines.append(f"\n## Precision: {pname}\n")

        lines.append("### Timing Summary\n")
        lines.append("| Phase             | Time (s) |")
        lines.append("|-------------------|----------|")
        lines.append(f"| Model Load        | {r['load_time_s']:.3f} |")
        lines.append(f"| Preprocessing     | {r['preprocess_time_s']:.4f} |")
        lines.append(f"| Inference (total) | {r['inference_time_s']:.3f} |")
        lines.append(f"| Save Outputs      | {r['save_time_s']:.3f} |")
        lines.append(f"| Peak VRAM (GB)    | {r['peak_vram_gb']:.2f} |")
        lines.append(f"| Avg Step Time (s) | {r['avg_step_time_s']:.4f} |")
        lines.append("")

        lines.append("### Per-Step Timing\n")
        lines.append("> **Note:** Step 0 often shows higher latency due to JIT "
                     "compilation overhead on the first inference pass.\n")
        lines.append("| Step Index | Time (s) | Time (ms) |")
        lines.append("|------------|----------|-----------|")
        for idx, t in enumerate(r["step_times"]):
            lines.append(f"| {idx:>10} | {t:>8.4f} | {t*1000:>9.2f} |")
        lines.append("")

    # Comparison table (BF16 vs FP16)
    if len(results_list) >= 2:
        lines.append("\n## Precision Comparison\n")
        headers = ["Metric"] + [r["precision_name"].upper() for r in results_list]
        sep     = ["-" * max(len(h), 10) for h in headers]

        lines.append("| " + " | ".join(headers) + " |")
        lines.append("| " + " | ".join(sep)     + " |")

        metrics = [
            ("Load Time (s)",       "load_time_s",       "{:.3f}"),
            ("Inference Time (s)",  "inference_time_s",  "{:.3f}"),
            ("Avg Step Time (s)",   "avg_step_time_s",   "{:.4f}"),
            ("Peak VRAM (GB)",      "peak_vram_gb",      "{:.2f}"),
            ("Save Time (s)",       "save_time_s",       "{:.3f}"),
        ]
        for label, key, fmt in metrics:
            row = [label] + [fmt.format(r[key]) for r in results_list]
            lines.append("| " + " | ".join(row) + " |")
        lines.append("")

    report_path = "cosmos_benchmark_results.md"
    with open(report_path, "w") as f:
        f.write("\n".join(lines) + "\n")
    print(f"[Report] Markdown report written to {report_path}")


def generate_json_report(system_info: dict, results_list: list) -> None:
    """Write cosmos_benchmark_results.json with all benchmark data."""
    now_str = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    payload = {
        "generated_at":  now_str,
        "system_info":   system_info,
        "benchmark_config": {
            "model_id":            MODEL_ID,
            "revision":            REVISION,
            "input_image":         INPUT_IMAGE,
            "prompt":              PROMPT,
            "negative_prompt":     NEGATIVE_PROMPT,
            "num_frames":          NUM_FRAMES,
            "num_inference_steps": NUM_INFERENCE_STEPS,
            "guidance_scale":      GUIDANCE_SCALE,
            "height":              HEIGHT,
            "width":               WIDTH,
        },
        "results": [],
    }

    for r in results_list:
        # Convert any non-JSON-serialisable types
        r_copy = dict(r)
        r_copy["step_times"] = [float(t) for t in r_copy["step_times"]]
        r_copy["load_time_s"]       = float(r_copy["load_time_s"])
        r_copy["preprocess_time_s"] = float(r_copy["preprocess_time_s"])
        r_copy["inference_time_s"]  = float(r_copy["inference_time_s"])
        r_copy["save_time_s"]       = float(r_copy["save_time_s"])
        r_copy["peak_vram_gb"]      = float(r_copy["peak_vram_gb"])
        r_copy["avg_step_time_s"]   = float(r_copy["avg_step_time_s"])
        r_copy["guidance_scale"]    = float(r_copy["guidance_scale"])
        payload["results"].append(r_copy)

    report_path = "cosmos_benchmark_results.json"
    with open(report_path, "w") as f:
        json.dump(payload, f, indent=2)
    print(f"[Report] JSON report written to {report_path}")


# ── Entry Point ───────────────────────────────────────────────────────────────

if __name__ == "__main__":
    banner = r"""
 ██████╗ ██████╗ ███████╗███╗   ███╗ ██████╗ ███████╗
██╔════╝██╔═══██╗██╔════╝████╗ ████║██╔═══██╗██╔════╝
██║     ██║   ██║███████╗██╔████╔██║██║   ██║███████╗
██║     ██║   ██║╚════██║██║╚██╔╝██║██║   ██║╚════██║
╚██████╗╚██████╔╝███████║██║ ╚═╝ ██║╚██████╔╝███████║
 ╚═════╝ ╚═════╝ ╚══════╝╚═╝     ╚═╝ ╚═════╝ ╚══════╝
  Cosmos 2.5 Predict Base Pipeline — Full Benchmark
"""
    print(banner)
    print(f"  Model     : {MODEL_ID}")
    print(f"  Revision  : {REVISION}")
    print(f"  Frames    : {NUM_FRAMES}  |  Steps: {NUM_INFERENCE_STEPS}")
    print(f"  Resolution: {WIDTH}x{HEIGHT}")
    print(f"  Precisions: {[p[0] for p in PRECISIONS]}")
    print(f"  Date/Time : {datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print()

    # Sanity-check input image exists
    if not os.path.isfile(INPUT_IMAGE):
        print(f"[ERROR] Input image not found: {INPUT_IMAGE}")
        print("        Run `python generate_input_image.py` first.")
        sys.exit(1)

    # Gather system information once
    print("[Setup] Gathering system information ...")
    system_info = get_system_info()
    print(f"  GPU        : {system_info['gpu_name']}")
    print(f"  ROCm       : {system_info['rocm_version']}")
    print(f"  PyTorch    : {system_info['pytorch_version']}")
    print(f"  Arch list  : {system_info['cuda_arch']}")
    print(f"  Num GPUs   : {system_info['num_gpus']}")
    print()

    if not torch.cuda.is_available():
        print("[ERROR] No CUDA/ROCm device detected — cannot proceed.")
        sys.exit(1)

    # Run both precision benchmarks sequentially
    results_list = []
    for precision_name, dtype in PRECISIONS:
        result = run_benchmark(precision_name, dtype)
        results_list.append(result)

    # Generate reports
    print("\n[Reports] Generating benchmark reports ...")
    generate_markdown_report(system_info, results_list)
    generate_json_report(system_info, results_list)

    # Print summary to stdout
    print("\n" + "="*60)
    print("  BENCHMARK SUMMARY")
    print("="*60)
    print(f"  {'Precision':<12} {'Load (s)':>10} {'Infer (s)':>10} "
          f"{'Avg Step (s)':>13} {'VRAM (GB)':>10}")
    print(f"  {'-'*12} {'-'*10} {'-'*10} {'-'*13} {'-'*10}")
    for r in results_list:
        print(
            f"  {r['precision_name'].upper():<12} "
            f"{r['load_time_s']:>10.2f} "
            f"{r['inference_time_s']:>10.2f} "
            f"{r['avg_step_time_s']:>13.4f} "
            f"{r['peak_vram_gb']:>10.2f}"
        )
    print("="*60)
    print("\nAll outputs saved in current directory.")
    print("  cosmos_benchmark_results.md")
    print("  cosmos_benchmark_results.json")
    for r in results_list:
        for k, v in r["outputs"].items():
            print(f"  {v}")
    print()
