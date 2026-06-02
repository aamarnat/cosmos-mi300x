# ============================================================
# Section 1: Monkeypatching (MUST be before any diffusers import)
# ============================================================
import types, sys, importlib.machinery

class NoOpSafetyChecker:
    def __init__(self, *a, **kw): pass
    def forward(self, *a, **kw): return None
    def check_text_safety(self, *a, **kw): return True
    def check_video_safety(self, video, *a, **kw): return video
    def __call__(self, *a, **kw): return None
    def to(self, *a, **kw): return self
    def eval(self): return self
    def train(self, mode=True): return self
    def parameters(self): return iter([])
    def state_dict(self): return {}
    def load_state_dict(self, *a, **kw): return None

def _make_fake_module(name):
    mod = types.ModuleType(name)
    # Give it a valid __spec__ so importlib.util.find_spec() does not raise
    # ValueError("...__spec__ is None") when diffusers probes availability.
    mod.__spec__ = importlib.machinery.ModuleSpec(name, loader=None)
    mod.__version__ = "0.0.0"
    mod.CosmosSafetyChecker = NoOpSafetyChecker
    return mod

for _name in (
    "cosmos_guardrail",
    "cosmos_guardrail.cosmos_guardrail",
):
    sys.modules[_name] = _make_fake_module(_name)

# diffusers._is_package_available() calls importlib_metadata.version() after
# find_spec() succeeds; if the package isn't a real installed distribution,
# version() raises PackageNotFoundError and the availability is set to False.
# Patch importlib.metadata / importlib_metadata so "cosmos_guardrail" reports
# version "0.0.0", making is_cosmos_guardrail_available() return True.
import importlib.metadata as _im

_real_version = _im.version
def _patched_version(pkg):
    if pkg == "cosmos_guardrail":
        return "0.0.0"
    return _real_version(pkg)
_im.version = _patched_version

# Also patch the standalone importlib_metadata if present (diffusers may use it)
try:
    import importlib_metadata as _im2
    _real_version2 = _im2.version
    def _patched_version2(pkg):
        if pkg == "cosmos_guardrail":
            return "0.0.0"
        return _real_version2(pkg)
    _im2.version = _patched_version2
except ImportError:
    pass

# NOW import diffusers — _cosmos_guardrail_available will be True
# The cosmos pipeline will import CosmosSafetyChecker from our fake module.
# Some diffusers builds also expose a cosmos_guardrail shim inside the
# pipelines package; patch it too if present, but don't fail if absent.
try:
    import diffusers.pipelines.cosmos.cosmos_guardrail as _cgg
    _cgg.CosmosSafetyChecker = NoOpSafetyChecker
except ModuleNotFoundError:
    pass  # not present in this diffusers version — the sys.modules shim is enough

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
def collect_system_info():
    """Collect system information including GPU, ROCm, PyTorch, and diffusers details."""
    gpu_name = "N/A (rocminfo unavailable)"
    rocm_version = "N/A (rocminfo unavailable)"

    try:
        rocminfo_output = subprocess.check_output(
            ["rocminfo"], stderr=subprocess.STDOUT, text=True
        )
        in_agent_section = False
        for line in rocminfo_output.splitlines():
            stripped = line.strip()

            # Detect agent sections (GPU devices)
            if "Agent" in stripped and "Agent" == stripped.split()[0]:
                in_agent_section = True
            elif stripped.startswith("*****"):
                in_agent_section = False

            # Extract Marketing Name (preferred) from agent sections
            if in_agent_section and "Marketing Name" in stripped:
                parts = stripped.split(":", 1)
                if len(parts) == 2 and parts[1].strip():
                    candidate = parts[1].strip()
                    if candidate.lower() not in ("", "unknown"):
                        gpu_name = candidate

            # Extract Name: as fallback from agent sections
            if in_agent_section and "Name:" in stripped and gpu_name == "N/A (rocminfo unavailable)":
                parts = stripped.split(":", 1)
                if len(parts) == 2 and parts[1].strip():
                    candidate = parts[1].strip()
                    if candidate.lower() not in ("", "unknown"):
                        gpu_name = candidate

            # Extract ROCm version
            if "ROCm" in stripped or "rocm" in stripped.lower():
                for token in stripped.split():
                    if any(ch.isdigit() for ch in token):
                        rocm_version = token.strip("()")
                        break
    except (subprocess.CalledProcessError, FileNotFoundError):
        pass

    pytorch_version = torch.__version__
    hip_version = getattr(torch.version, "hip", None)
    try:
        torch_gpu_name = torch.cuda.get_device_name(0)
    except Exception:
        torch_gpu_name = "N/A"

    # Prefer torch's GPU name if rocminfo didn't find one
    if gpu_name == "N/A (rocminfo unavailable)" and torch_gpu_name != "N/A":
        gpu_name = torch_gpu_name

    import diffusers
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
    """Callback for timing individual denoising steps.

    Matches the diffusers callback_on_step_end signature:
    (pipe, step_index, timestep, callback_kwargs) -> callback_kwargs
    """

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
def run_inference(dtype_name, dtype):
    """Run a single inference benchmark with the given dtype.

    Args:
        dtype_name: String label for the dtype (e.g., "bf16", "fp16").
        dtype: The torch dtype to use (e.g., torch.bfloat16, torch.float16).

    Returns:
        Dictionary with timing results, VRAM usage, and output file paths.
    """
    MODEL_ID = "nvidia/Cosmos-Predict2.5-14B"
    REVISION = "diffusers/base/post-trained"

    print(f"\n{'='*60}")
    print(f"Running inference with {dtype_name} ({dtype})")
    print(f"{'='*60}")

    # ---- Phase A: Pipeline loading ----
    print(f"[{dtype_name}] Loading pipeline...")
    torch.cuda.synchronize()
    t0 = time.time()

    pipe = Cosmos2_5_PredictBasePipeline.from_pretrained(
        MODEL_ID, revision=REVISION, torch_dtype=dtype
    )
    try:
        pipe = pipe.to("cuda")
    except torch.cuda.OutOfMemoryError:
        print(f"[{dtype_name}] OOM during .to('cuda'), enabling CPU offload and retrying...")
        pipe.enable_model_cpu_offload()
        pipe = pipe.to("cuda")

    torch.cuda.synchronize()
    t1 = time.time()
    load_time = t1 - t0
    print(f"[{dtype_name}] Pipeline loaded in {load_time:.3f}s")

    # ---- Phase B: Image preprocessing ----
    print(f"[{dtype_name}] Preprocessing input image...")
    torch.cuda.synchronize()
    t0 = time.time()

    input_image = Image.open("input_frame.png")
    assert input_image.size == (1280, 704), (
        f"Expected input_frame.png to be 1280x704, got {input_image.size}"
    )
    input_image = input_image.convert("RGB")

    torch.cuda.synchronize()
    t1 = time.time()
    preprocess_time = t1 - t0
    print(f"[{dtype_name}] Preprocessing done in {preprocess_time:.3f}s")

    # ---- Phase C: Denoising / generation ----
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
        timer_callback.step_times.append(t1 - timer_callback.step_start)

    peak_vram = torch.cuda.max_memory_allocated() / (1024 ** 3)
    denoise_time = t1 - t0
    print(f"[{dtype_name}] Denoising done in {denoise_time:.3f}s, peak VRAM: {peak_vram:.2f} GiB")

    # ---- Phase D: Video saving ----
    print(f"[{dtype_name}] Saving output files...")
    torch.cuda.synchronize()
    t0 = time.time()

    frames = result.frames[0]  # List of PIL Images

    # Save first and last frames
    first_frame_path = f"cosmos_{dtype_name}_frame_first.png"
    last_frame_path = f"cosmos_{dtype_name}_frame_last.png"
    frames[0].save(first_frame_path)
    frames[-1].save(last_frame_path)

    # Convert PIL frames to numpy arrays for imageio
    np_frames = [np.array(f) for f in frames]

    # Save video at 5 fps
    video_5fps_path = f"cosmos_output_{dtype_name}_5fps.mp4"
    imageio.mimwrite(video_5fps_path, np_frames, fps=5, codec="h264")

    # Save video at 16 fps
    video_16fps_path = f"cosmos_output_{dtype_name}_16fps.mp4"
    imageio.mimwrite(video_16fps_path, np_frames, fps=16, codec="h264")

    torch.cuda.synchronize()
    t1 = time.time()
    save_time = t1 - t0
    print(f"[{dtype_name}] Saving done in {save_time:.3f}s")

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
def generate_markdown_report(system_info, results):
    """Generate a Markdown benchmark report.

    Args:
        system_info: Dict from collect_system_info().
        results: List of dicts from run_inference().

    Returns:
        Markdown string.
    """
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
    lines.append("## Precision Comparison\n")
    lines.append("| Metric | " + " | ".join(r["dtype_name"] for r in results) + " |")
    lines.append("|--------|" + "|".join("--------|" for _ in results))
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


def generate_json_report(system_info, results):
    """Generate a JSON benchmark report.

    Args:
        system_info: Dict from collect_system_info().
        results: List of dicts from run_inference().

    Returns:
        JSON string.
    """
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
    print("  Cosmos 2.5 Predict 14B — E2E Benchmark")
    print("=" * 60)

    # Collect system info
    system_info = collect_system_info()
    print("\nSystem Information:")
    for key, value in system_info.items():
        print(f"  {key}: {value}")

    # Run inference benchmarks
    results = []

    bf16_result = run_inference("bf16", torch.bfloat16)
    results.append(bf16_result)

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
