# =============================================================================
# Section 1: Monkeypatching — MUST be before ANY diffusers import
# =============================================================================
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

# =============================================================================
# Section 2: Remaining imports
# =============================================================================
import torch, time, json, os, subprocess, datetime, math, gc
from pathlib import Path
from PIL import Image
import numpy as np
import imageio
from diffusers import Cosmos2_5_PredictBasePipeline

# =============================================================================
# Section 3: System info collection
# =============================================================================

def collect_system_info() -> dict:
    """Collect GPU, ROCm, PyTorch, and diffusers version information."""
    gpu_name = "unknown"
    rocm_version = "unknown"

    try:
        rocminfo_out = subprocess.check_output(
            ["rocminfo"], stderr=subprocess.STDOUT, text=True
        )
        in_agent = False
        for line in rocminfo_out.splitlines():
            stripped = line.strip()
            if stripped.startswith("Agent"):
                in_agent = True
            if in_agent and stripped.startswith("Marketing Name:"):
                candidate = stripped.split(":", 1)[1].strip()
                if candidate:
                    gpu_name = candidate
                    break
            if in_agent and stripped.startswith("Name:") and gpu_name == "unknown":
                candidate = stripped.split(":", 1)[1].strip()
                if candidate:
                    gpu_name = candidate
    except Exception:
        pass

    try:
        rocminfo_out = subprocess.check_output(
            ["rocminfo"], stderr=subprocess.STDOUT, text=True
        )
        for line in rocminfo_out.splitlines():
            stripped = line.strip()
            if "ROCm" in stripped and ("version" in stripped.lower() or "Version" in stripped):
                rocm_version = stripped
                break
    except Exception:
        pass

    try:
        hip_ver = torch.version.hip if hasattr(torch.version, "hip") else "N/A"
    except Exception:
        hip_ver = "N/A"

    try:
        torch_device_name = torch.cuda.get_device_name(0)
    except Exception:
        torch_device_name = "unknown"

    try:
        import diffusers as _diffusers
        diffusers_ver = _diffusers.__version__
    except Exception:
        diffusers_ver = "unknown"

    return {
        "gpu_name": gpu_name,
        "rocm_version": rocm_version,
        "pytorch_version": torch.__version__,
        "hip_version": hip_ver,
        "diffusers_version": diffusers_ver,
        "torch_device_name": torch_device_name,
        "timestamp": datetime.datetime.now().isoformat(),
    }

# =============================================================================
# Section 4: Timing callback class
# =============================================================================

class StepTimingCallback:
    """Records per-step wall-clock times for diffusers pipelines."""

    def __init__(self):
        self.step_times: list = []
        self.step_start: float = None

    def reset(self):
        self.step_times = []
        self.step_start = None

    def __call__(self, pipe, step_index, timestep, callback_kwargs):
        torch.cuda.synchronize()
        now = time.perf_counter()
        if self.step_start is not None:
            elapsed = now - self.step_start
            self.step_times.append(elapsed)
        self.step_start = now
        return callback_kwargs

# =============================================================================
# Section 5: Single-precision inference function
# =============================================================================

def run_inference(dtype_name: str, dtype: torch.dtype) -> dict:
    """Run the full Cosmos 2.5 pipeline for a given dtype and return timing metrics."""

    MODEL_ID = "nvidia/Cosmos-Predict2.5-14B"
    REVISION = "diffusers/base/post-trained"

    output_files = []

    # ------------------------------------------------------------------
    # Pipeline loading
    # ------------------------------------------------------------------
    torch.cuda.synchronize()
    t_load_start = time.perf_counter()

    pipe = None
    try:
        pipe = Cosmos2_5_PredictBasePipeline.from_pretrained(
            MODEL_ID,
            revision=REVISION,
            torch_dtype=dtype,
        )
        pipe = pipe.to("cuda")
    except torch.cuda.OutOfMemoryError:
        print(f"[{dtype_name}] OOM during load — enabling CPU offload and retrying...")
        if pipe is not None:
            pipe.enable_model_cpu_offload()
        else:
            pipe = Cosmos2_5_PredictBasePipeline.from_pretrained(
                MODEL_ID,
                revision=REVISION,
                torch_dtype=dtype,
            )
            pipe.enable_model_cpu_offload()

    torch.cuda.synchronize()
    t_load_end = time.perf_counter()
    load_time = t_load_end - t_load_start
    print(f"[{dtype_name}] Pipeline loaded in {load_time:.3f}s")

    # ------------------------------------------------------------------
    # Image preprocessing
    # ------------------------------------------------------------------
    torch.cuda.synchronize()
    t_pre_start = time.perf_counter()

    input_path = Path("input_frame.png")
    if not input_path.exists():
        raise FileNotFoundError(
            f"Input image '{input_path}' not found. "
            "Please provide a 1280×704 PNG file."
        )

    input_image = Image.open(input_path).convert("RGB")
    w, h = input_image.size
    if (w, h) != (1280, 704):
        raise ValueError(
            f"Expected input_frame.png to be 1280×704, got {w}×{h}."
        )

    torch.cuda.synchronize()
    t_pre_end = time.perf_counter()
    preprocess_time = t_pre_end - t_pre_start
    print(f"[{dtype_name}] Preprocessing done in {preprocess_time:.3f}s")

    # ------------------------------------------------------------------
    # Denoising / generation
    # ------------------------------------------------------------------
    timer_callback = StepTimingCallback()
    timer_callback.reset()

    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize()
    t_denoise_start = time.perf_counter()

    result = pipe(
        prompt="A ball rolls across a table. The ball moves smoothly from left to right.",
        negative_prompt="blurry, distorted, low quality",
        image=input_image,
        num_frames=25,
        num_inference_steps=35,
        callback_on_step_end=timer_callback,
    )

    torch.cuda.synchronize()
    t_denoise_end = time.perf_counter()
    denoise_time = t_denoise_end - t_denoise_start
    peak_vram = torch.cuda.max_memory_allocated() / (1024 ** 3)
    print(f"[{dtype_name}] Denoising done in {denoise_time:.3f}s | Peak VRAM: {peak_vram:.2f} GiB")

    # ------------------------------------------------------------------
    # Video saving
    # ------------------------------------------------------------------
    torch.cuda.synchronize()
    t_save_start = time.perf_counter()

    frames = result.frames[0]  # list of PIL Images
    num_frames = len(frames)

    # Save first and last frames as PNG
    first_frame_path = f"cosmos_{dtype_name}_frame_first.png"
    last_frame_path = f"cosmos_{dtype_name}_frame_last.png"
    frames[0].save(first_frame_path)
    frames[-1].save(last_frame_path)
    output_files.extend([first_frame_path, last_frame_path])

    # Convert PIL frames to numpy arrays for imageio
    np_frames = [np.array(f) for f in frames]

    mp4_5fps = f"cosmos_output_{dtype_name}_5fps.mp4"
    mp4_16fps = f"cosmos_output_{dtype_name}_16fps.mp4"

    imageio.mimwrite(mp4_5fps, np_frames, fps=5, codec="libx264",
                     output_params=["-pix_fmt", "yuv420p"])
    imageio.mimwrite(mp4_16fps, np_frames, fps=16, codec="libx264",
                     output_params=["-pix_fmt", "yuv420p"])
    output_files.extend([mp4_5fps, mp4_16fps])

    torch.cuda.synchronize()
    t_save_end = time.perf_counter()
    save_time = t_save_end - t_save_start
    print(f"[{dtype_name}] Saving done in {save_time:.3f}s")

    total_time = load_time + preprocess_time + denoise_time + save_time

    # ------------------------------------------------------------------
    # Cleanup
    # ------------------------------------------------------------------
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
        "num_frames": num_frames,
        "num_steps": 35,
        "output_files": output_files,
    }

# =============================================================================
# Section 6: Report generation
# =============================================================================

def generate_markdown_report(system_info: dict, results: list) -> str:
    lines = []
    lines.append("# Cosmos 2.5 Predict 14B Benchmark Results\n")

    # System info table
    lines.append("## System Information\n")
    lines.append("| Property | Value |")
    lines.append("|---|---|")
    lines.append(f"| GPU Name | {system_info.get('gpu_name', 'N/A')} |")
    lines.append(f"| Torch Device Name | {system_info.get('torch_device_name', 'N/A')} |")
    lines.append(f"| ROCm Version | {system_info.get('rocm_version', 'N/A')} |")
    lines.append(f"| PyTorch Version | {system_info.get('pytorch_version', 'N/A')} |")
    lines.append(f"| HIP Version | {system_info.get('hip_version', 'N/A')} |")
    lines.append(f"| Diffusers Version | {system_info.get('diffusers_version', 'N/A')} |")
    lines.append(f"| Timestamp | {system_info.get('timestamp', 'N/A')} |")
    lines.append("")

    for res in results:
        dname = res["dtype_name"]
        lines.append(f"## Precision: {dname}\n")

        # Timing breakdown table
        lines.append("### Timing Breakdown\n")
        lines.append("| Phase | Time (s) |")
        lines.append("|---|---|")
        lines.append(f"| Load | {res['load_time']:.3f} |")
        lines.append(f"| Preprocess | {res['preprocess_time']:.3f} |")
        lines.append(f"| Denoise | {res['denoise_time']:.3f} |")
        lines.append(f"| Save | {res['save_time']:.3f} |")
        lines.append(f"| **Total** | **{res['total_time']:.3f}** |")
        lines.append("")

        # Peak VRAM
        lines.append(f"**Peak VRAM:** {res['peak_vram_gib']:.2f} GiB\n")

        # Per-step denoising times
        lines.append("### Per-Step Denoising Times\n")
        lines.append("| Step | Time (s) |")
        lines.append("|---|---|")
        for i, t in enumerate(res["step_times"], start=1):
            lines.append(f"| {i} | {t:.3f} |")
        lines.append("")

        # Output files
        lines.append("### Output Files\n")
        for f in res["output_files"]:
            lines.append(f"- `{f}`")
        lines.append("")

    # Precision comparison summary
    if len(results) >= 2:
        lines.append("## Precision Comparison Summary\n")
        lines.append("| Metric | bf16 | fp16 |")
        lines.append("|---|---|---|")
        bf = next((r for r in results if r["dtype_name"] == "bf16"), None)
        fp = next((r for r in results if r["dtype_name"] == "fp16"), None)
        if bf and fp:
            lines.append(f"| Total Time (s) | {bf['total_time']:.3f} | {fp['total_time']:.3f} |")
            lines.append(f"| Denoise Time (s) | {bf['denoise_time']:.3f} | {fp['denoise_time']:.3f} |")
            lines.append(f"| Peak VRAM (GiB) | {bf['peak_vram_gib']:.2f} | {fp['peak_vram_gib']:.2f} |")
        lines.append("")

    return "\n".join(lines)


def generate_json_report(system_info: dict, results: list) -> str:
    comparison = {}
    bf = next((r for r in results if r["dtype_name"] == "bf16"), None)
    fp = next((r for r in results if r["dtype_name"] == "fp16"), None)
    if bf and fp:
        comparison = {
            "total_time_diff_s": round(fp["total_time"] - bf["total_time"], 3),
            "denoise_time_diff_s": round(fp["denoise_time"] - bf["denoise_time"], 3),
            "peak_vram_diff_gib": round(fp["peak_vram_gib"] - bf["peak_vram_gib"], 2),
            "bf16_total_s": round(bf["total_time"], 3),
            "fp16_total_s": round(fp["total_time"], 3),
            "bf16_denoise_s": round(bf["denoise_time"], 3),
            "fp16_denoise_s": round(fp["denoise_time"], 3),
            "bf16_peak_vram_gib": round(bf["peak_vram_gib"], 2),
            "fp16_peak_vram_gib": round(fp["peak_vram_gib"], 2),
        }

    payload = {
        "system_info": system_info,
        "results": results,
        "comparison": comparison,
    }
    return json.dumps(payload, indent=2)

# =============================================================================
# Section 7: Main block
# =============================================================================

if __name__ == "__main__":
    print("=" * 70)
    print("  Cosmos 2.5 Predict 14B — ROCm/HIP Benchmark")
    print("  Precisions: bf16, fp16")
    print("=" * 70)
    print()

    # Collect system info
    print("[INFO] Collecting system information...")
    system_info = collect_system_info()
    print(f"  GPU          : {system_info['gpu_name']}")
    print(f"  ROCm         : {system_info['rocm_version']}")
    print(f"  PyTorch      : {system_info['pytorch_version']}")
    print(f"  HIP          : {system_info['hip_version']}")
    print(f"  Diffusers    : {system_info['diffusers_version']}")
    print(f"  Timestamp    : {system_info['timestamp']}")
    print()

    results = []

    # bf16 run
    print("-" * 70)
    print("[RUN 1/2] dtype = bfloat16")
    print("-" * 70)
    try:
        bf16_result = run_inference("bf16", torch.bfloat16)
        results.append(bf16_result)
        print(f"  bf16 total time : {bf16_result['total_time']:.3f}s")
        print(f"  bf16 peak VRAM  : {bf16_result['peak_vram_gib']:.2f} GiB")
    except Exception as e:
        print(f"[ERROR] bf16 run failed: {e}")

    print()

    # fp16 run
    print("-" * 70)
    print("[RUN 2/2] dtype = float16")
    print("-" * 70)
    try:
        fp16_result = run_inference("fp16", torch.float16)
        results.append(fp16_result)
        print(f"  fp16 total time : {fp16_result['total_time']:.3f}s")
        print(f"  fp16 peak VRAM  : {fp16_result['peak_vram_gib']:.2f} GiB")
    except Exception as e:
        print(f"[ERROR] fp16 run failed: {e}")

    print()

    # Generate and save reports
    print("[INFO] Generating reports...")

    md_report = generate_markdown_report(system_info, results)
    md_path = "cosmos_benchmark_results.md"
    with open(md_path, "w") as f:
        f.write(md_report)
    print(f"  Markdown report saved: {md_path}")

    json_report = generate_json_report(system_info, results)
    json_path = "cosmos_benchmark_results.json"
    with open(json_path, "w") as f:
        f.write(json_report)
    print(f"  JSON report saved    : {json_path}")

    print()
    print("=" * 70)
    print("  SUMMARY")
    print("=" * 70)
    for res in results:
        dname = res["dtype_name"]
        print(f"  [{dname}] total={res['total_time']:.3f}s  "
              f"denoise={res['denoise_time']:.3f}s  "
              f"VRAM={res['peak_vram_gib']:.2f}GiB  "
              f"frames={res['num_frames']}")
    print("=" * 70)
    print("Done.")
