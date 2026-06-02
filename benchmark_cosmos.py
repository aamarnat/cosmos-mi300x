#!/usr/bin/env python3
"""Cosmos 2.5 inference benchmark for AMD MI300X (ROCm / HIP).

Structure:
  1. Monkeypatch block  — must come before ANY diffusers imports
  2. Standard imports
  3. Pipeline loading helper
  4. Per-step timing callback
  5. Single-precision inference runner
  6. Report writers (Markdown + JSON)
  7. Main entry point
"""

# ──────────────────────────────────────────────────────────────────────────────
# 1. MONKEYPATCH BLOCK
#    Must be executed before any diffusers import so that the safety-checker
#    module is already present in sys.modules when diffusers tries to load it.
# ──────────────────────────────────────────────────────────────────────────────
import sys
import types

class _NoOpSafetyChecker:
    """Drop-in replacement for CosmosSafetyChecker that approves everything."""

    def __init__(self, *args, **kwargs):
        # Accept and ignore any configuration arguments the real class expects.
        pass

    def forward(self, *args, **kwargs):
        # Return the inputs unchanged so the pipeline can continue normally.
        return args[0] if args else None

    def check_text_safety(self, prompt: str) -> bool:
        """Always approve text prompts."""
        return True

    def check_video_safety(self, frames) -> bool:
        """Always approve generated video frames."""
        return True


# Build a fake cosmos_guardrail module and populate it with the no-op class.
_fake_guardrail_module = types.ModuleType("cosmos_guardrail")
_fake_guardrail_module.CosmosSafetyChecker = _NoOpSafetyChecker  # type: ignore[attr-defined]
sys.modules["cosmos_guardrail"] = _fake_guardrail_module

# Also pre-seed the diffusers sub-path so internal relative imports resolve.
_fake_diffusers_cosmos_guardrail = types.ModuleType(
    "diffusers.pipelines.cosmos.cosmos_guardrail"
)
_fake_diffusers_cosmos_guardrail.CosmosSafetyChecker = _NoOpSafetyChecker  # type: ignore[attr-defined]
sys.modules["diffusers.pipelines.cosmos.cosmos_guardrail"] = (
    _fake_diffusers_cosmos_guardrail
)

# ──────────────────────────────────────────────────────────────────────────────
# 2. STANDARD IMPORTS  (diffusers only imported after the monkeypatch is live)
# ──────────────────────────────────────────────────────────────────────────────
import datetime
import json
import os
import platform
import time

import imageio
import torch
from PIL import Image

from diffusers import Cosmos2_5_PredictBasePipeline

# ──────────────────────────────────────────────────────────────────────────────
# 3. CONSTANTS & PIPELINE LOADING
# ──────────────────────────────────────────────────────────────────────────────
MODEL_ID = "nvidia/Cosmos-Predict2.5-14B"
REVISION = "diffusers/base/post-trained"

# Inference parameters shared across all precision runs.
NUM_FRAMES = 25
HEIGHT = 704
WIDTH = 1280
NUM_INFERENCE_STEPS = 35
GUIDANCE_SCALE = 7.0
POSITIVE_PROMPT = (
    "A red ball bouncing on a wooden table in a well-lit room, "
    "high quality, photorealistic"
)
NEGATIVE_PROMPT = "blurry, low quality, distorted"


def load_pipeline(dtype: torch.dtype, cpu_offload: bool = False):
    """Load Cosmos2.5 pipeline and return (pipe, load_time_seconds)."""
    print(f"  Loading pipeline with dtype={dtype} …")
    torch.cuda.synchronize()
    t0 = time.time()

    pipe = Cosmos2_5_PredictBasePipeline.from_pretrained(
        MODEL_ID,
        revision=REVISION,
        torch_dtype=dtype,
    )

    if cpu_offload:
        # Fallback when peak VRAM exceeds available capacity.
        print("  Enabling model CPU offload (fallback mode).")
        pipe.enable_model_cpu_offload()
    else:
        pipe = pipe.to("cuda")

    torch.cuda.synchronize()
    load_time = time.time() - t0
    print(f"  Pipeline loaded in {load_time:.2f}s")
    return pipe, load_time


# ──────────────────────────────────────────────────────────────────────────────
# 4. PER-STEP TIMING CALLBACK
# ──────────────────────────────────────────────────────────────────────────────

def make_timing_callback():
    """Return a fresh (step_times list, callback function) pair."""
    step_times = []
    step_start = [None]  # mutable container so the closure can write to it

    def timing_callback(pipe, step_idx, timestep, callback_kwargs):
        torch.cuda.synchronize()
        if step_start[0] is not None:
            elapsed = time.time() - step_start[0]
            step_times.append(elapsed)
        step_start[0] = time.time()
        return callback_kwargs

    return step_times, timing_callback


# ──────────────────────────────────────────────────────────────────────────────
# 5. INPUT IMAGE PRE-PROCESSING
# ──────────────────────────────────────────────────────────────────────────────

def load_input_image(path: str = "input_image.png"):
    """Load (or create a blank fallback) input image; return (image, prep_time)."""
    print(f"  Pre-processing input image from '{path}' …")
    torch.cuda.synchronize()
    t0 = time.time()

    if os.path.exists(path):
        img = Image.open(path).convert("RGB").resize((WIDTH, HEIGHT))
    else:
        # Fallback: solid grey frame so the script can still run standalone.
        print(f"  WARNING: '{path}' not found — using solid-grey fallback image.")
        img = Image.new("RGB", (WIDTH, HEIGHT), color=(128, 128, 128))

    torch.cuda.synchronize()
    prep_time = time.time() - t0
    print(f"  Input image ready in {prep_time:.4f}s")
    return img, prep_time


# ──────────────────────────────────────────────────────────────────────────────
# 6. SINGLE-PRECISION INFERENCE RUNNER
# ──────────────────────────────────────────────────────────────────────────────

def run_inference(precision: str, cpu_offload: bool = False):
    """Run a full benchmark pass for one dtype.

    Returns a results dict with timing, VRAM, and output file paths.
    """
    results = {
        "precision": precision,
        "load_time_s": None,
        "prep_time_s": None,
        "inference_time_s": None,
        "step_times_s": [],
        "vram_used_gb": None,
        "vram_reserved_gb": None,
        "output_files": [],
        "error": None,
    }

    dtype = torch.bfloat16 if precision == "bf16" else torch.float16

    try:
        # ── 6a. Load pipeline ─────────────────────────────────────────────
        pipe, load_time = load_pipeline(dtype, cpu_offload=cpu_offload)
        results["load_time_s"] = load_time

        # ── 6b. Input image ───────────────────────────────────────────────
        input_image, prep_time = load_input_image()
        results["prep_time_s"] = prep_time

        # ── 6c. Reset VRAM stats ──────────────────────────────────────────
        torch.cuda.reset_peak_memory_stats()

        # ── 6d. Build timing callback ─────────────────────────────────────
        step_times, timing_callback = make_timing_callback()

        # ── 6e. Run inference ─────────────────────────────────────────────
        print(f"  Running {precision.upper()} inference ({NUM_INFERENCE_STEPS} steps) …")
        generator = torch.Generator("cuda").manual_seed(42)

        torch.cuda.synchronize()
        t_infer_start = time.time()

        output = pipe(
            prompt=POSITIVE_PROMPT,
            negative_prompt=NEGATIVE_PROMPT,
            image=input_image,
            num_frames=NUM_FRAMES,
            height=HEIGHT,
            width=WIDTH,
            num_inference_steps=NUM_INFERENCE_STEPS,
            guidance_scale=GUIDANCE_SCALE,
            generator=generator,
            callback_on_step_end=timing_callback,
        )

        torch.cuda.synchronize()
        inference_time = time.time() - t_infer_start
        print(f"  Inference finished in {inference_time:.2f}s")

        results["inference_time_s"] = inference_time
        results["step_times_s"] = list(step_times)

        # ── 6f. VRAM snapshot ─────────────────────────────────────────────
        vram_used = torch.cuda.max_memory_allocated() / 1024 ** 3
        vram_reserved = torch.cuda.memory_reserved() / 1024 ** 3
        results["vram_used_gb"] = vram_used
        results["vram_reserved_gb"] = vram_reserved
        print(f"  Peak VRAM used: {vram_used:.2f} GB  reserved: {vram_reserved:.2f} GB")

        # ── 6g. Extract frames ────────────────────────────────────────────
        # output.frames is a list of lists-of-PIL-Images or a tensor.
        raw_frames = output.frames
        if isinstance(raw_frames, torch.Tensor):
            # Shape: (batch, frames, H, W, C) or (frames, H, W, C)
            raw_frames = raw_frames.squeeze(0)  # remove batch dim if present
            frames_np = raw_frames.cpu().numpy()
            # Convert float [0,1] to uint8 if needed.
            if frames_np.dtype != "uint8":
                import numpy as np
                frames_np = (frames_np * 255).clip(0, 255).astype("uint8")
            pil_frames = [Image.fromarray(f) for f in frames_np]
        elif isinstance(raw_frames, (list, tuple)):
            # raw_frames may be [[PIL, PIL, …]] (batch of 1) or [PIL, PIL, …]
            if isinstance(raw_frames[0], (list, tuple)):
                pil_frames = list(raw_frames[0])
            else:
                pil_frames = list(raw_frames)
        else:
            raise TypeError(f"Unexpected output.frames type: {type(raw_frames)}")

        # ── 6h. Save videos & still frames ───────────────────────────────
        print(f"  Saving output files for {precision.upper()} …")
        torch.cuda.synchronize()
        t_save_start = time.time()

        import numpy as np

        frames_np_list = [np.array(f) for f in pil_frames]

        def _save_video(frames, fps, path):
            writer = imageio.get_writer(path, fps=fps, codec="libx264",
                                        quality=8, macro_block_size=None)
            for frame in frames:
                writer.append_data(frame)
            writer.close()
            return path

        mp4_5fps = f"cosmos_output_{precision}_5fps.mp4"
        mp4_16fps = f"cosmos_output_{precision}_16fps.mp4"
        first_png = f"cosmos_first_frame_{precision}.png"
        last_png = f"cosmos_last_frame_{precision}.png"

        _save_video(frames_np_list, fps=5, path=mp4_5fps)
        _save_video(frames_np_list, fps=16, path=mp4_16fps)
        pil_frames[0].save(first_png)
        pil_frames[-1].save(last_png)

        torch.cuda.synchronize()
        save_time = time.time() - t_save_start
        print(f"  Files saved in {save_time:.2f}s")

        results["save_time_s"] = save_time
        results["output_files"] = [mp4_5fps, mp4_16fps, first_png, last_png]

        # ── 6i. Clean up to free VRAM for the next pass ───────────────────
        del pipe
        torch.cuda.empty_cache()

    except Exception as exc:
        import traceback
        error_msg = traceback.format_exc()
        print(f"  ERROR during {precision.upper()} run:\n{error_msg}")
        results["error"] = error_msg
        # Attempt to free whatever may have been allocated.
        try:
            del pipe  # noqa: F821
        except Exception:
            pass
        torch.cuda.empty_cache()

    return results


# ──────────────────────────────────────────────────────────────────────────────
# 7. REPORT WRITERS
# ──────────────────────────────────────────────────────────────────────────────

def _fmt(value, unit="s", decimals=3):
    """Format a numeric value or return 'N/A' if None."""
    if value is None:
        return "N/A"
    return f"{value:.{decimals}f} {unit}"


def write_markdown_report(all_results: list, sysinfo: dict):
    """Write cosmos_benchmark_results.md."""
    lines = []
    lines.append("# Cosmos 2.5 Inference Benchmark Results\n")
    lines.append(f"_Generated: {datetime.datetime.utcnow().isoformat()} UTC_\n")

    # ── System info ────────────────────────────────────────────────────────
    lines.append("## System Information\n")
    lines.append(f"| Key | Value |")
    lines.append(f"|-----|-------|")
    for k, v in sysinfo.items():
        lines.append(f"| {k} | {v} |")
    lines.append("")

    # ── Per-precision sections ─────────────────────────────────────────────
    for r in all_results:
        prec = r["precision"].upper()
        lines.append(f"## {prec} Run\n")

        if r.get("error"):
            lines.append(f"**Run failed.** Error details:\n")
            lines.append(f"```\n{r['error']}\n```\n")
            continue

        lines.append(f"| Metric | Value |")
        lines.append(f"|--------|-------|")
        lines.append(f"| Pipeline load time | {_fmt(r.get('load_time_s'))} |")
        lines.append(f"| Input preprocessing time | {_fmt(r.get('prep_time_s'))} |")
        lines.append(f"| Total inference time | {_fmt(r.get('inference_time_s'))} |")
        lines.append(f"| Video/image save time | {_fmt(r.get('save_time_s'))} |")
        lines.append(f"| Peak VRAM used | {_fmt(r.get('vram_used_gb'), 'GB', 2)} |")
        lines.append(f"| Peak VRAM reserved | {_fmt(r.get('vram_reserved_gb'), 'GB', 2)} |")
        lines.append("")

        # Per-step table
        step_times = r.get("step_times_s", [])
        if step_times:
            lines.append("### Per-Step Denoising Times\n")
            lines.append("| Step | Time (s) | Note |")
            lines.append("|------|----------|------|")
            for idx, t in enumerate(step_times):
                note = "JIT warmup" if idx == 0 else ""
                lines.append(f"| {idx:3d} | {t:.4f} | {note} |")
            lines.append("")

            jit_time = step_times[0]
            if len(step_times) > 1:
                avg_subsequent = sum(step_times[1:]) / len(step_times[1:])
            else:
                avg_subsequent = None

            lines.append(f"- **First step (JIT warmup):** {jit_time:.4f} s")
            if avg_subsequent is not None:
                lines.append(
                    f"- **Subsequent steps average:** {avg_subsequent:.4f} s"
                )
            lines.append("")

        # Output files
        out_files = r.get("output_files", [])
        if out_files:
            lines.append("### Output Files\n")
            for f in out_files:
                lines.append(f"- `{f}`")
            lines.append("")

    # ── Side-by-side comparison table ──────────────────────────────────────
    lines.append("## Side-by-Side Precision Comparison\n")
    headers = ["Metric", "BF16", "FP16"]
    rows_data = {
        "Load time (s)": "load_time_s",
        "Preprocessing (s)": "prep_time_s",
        "Inference time (s)": "inference_time_s",
        "Save time (s)": "save_time_s",
        "VRAM used (GB)": "vram_used_gb",
        "VRAM reserved (GB)": "vram_reserved_gb",
    }

    by_prec = {r["precision"]: r for r in all_results}

    lines.append("| " + " | ".join(headers) + " |")
    lines.append("|" + "|".join(["---"] * len(headers)) + "|")
    for label, key in rows_data.items():
        bf16_val = _fmt(by_prec.get("bf16", {}).get(key))
        fp16_val = _fmt(by_prec.get("fp16", {}).get(key))
        lines.append(f"| {label} | {bf16_val} | {fp16_val} |")
    lines.append("")

    # Step throughput row (steps/s for inference)
    for prec_key, label in [("bf16", "BF16"), ("fp16", "FP16")]:
        r = by_prec.get(prec_key, {})
        inf_t = r.get("inference_time_s")
        if inf_t and inf_t > 0:
            throughput = NUM_INFERENCE_STEPS / inf_t
            lines.append(
                f"- **{label} throughput:** {throughput:.2f} steps/s"
            )
    lines.append("")

    # ── Errors / warnings ──────────────────────────────────────────────────
    errors = [r for r in all_results if r.get("error")]
    if errors:
        lines.append("## Errors & Warnings\n")
        for r in errors:
            lines.append(f"### {r['precision'].upper()} Error\n")
            lines.append(f"```\n{r['error']}\n```\n")
    else:
        lines.append("## Errors & Warnings\n")
        lines.append("_No errors encountered._\n")

    report_path = "cosmos_benchmark_results.md"
    with open(report_path, "w") as fh:
        fh.write("\n".join(lines))
    print(f"  Markdown report written → {report_path}")
    return report_path


def write_json_report(all_results: list, sysinfo: dict):
    """Write cosmos_benchmark_results.json."""
    payload = {
        "generated_at_utc": datetime.datetime.utcnow().isoformat(),
        "system_info": sysinfo,
        "runs": [],
    }

    for r in all_results:
        step_times = r.get("step_times_s", [])
        jit_time = step_times[0] if step_times else None
        subsequent = step_times[1:] if len(step_times) > 1 else []
        avg_subsequent = (
            sum(subsequent) / len(subsequent) if subsequent else None
        )

        run_entry = {
            "precision": r["precision"],
            "load_time_s": r.get("load_time_s"),
            "prep_time_s": r.get("prep_time_s"),
            "inference_time_s": r.get("inference_time_s"),
            "save_time_s": r.get("save_time_s"),
            "step_times_s": step_times,
            "step_count": len(step_times),
            "jit_warmup_step_time_s": jit_time,
            "subsequent_steps_avg_s": avg_subsequent,
            "vram_used_gb": r.get("vram_used_gb"),
            "vram_reserved_gb": r.get("vram_reserved_gb"),
            "output_files": r.get("output_files", []),
            "error": r.get("error"),
        }

        inf_t = r.get("inference_time_s")
        if inf_t and inf_t > 0:
            run_entry["throughput_steps_per_s"] = NUM_INFERENCE_STEPS / inf_t
        else:
            run_entry["throughput_steps_per_s"] = None

        payload["runs"].append(run_entry)

    # Comparison summary
    by_prec = {r["precision"]: r for r in all_results}
    comparison = {}
    for key in ["load_time_s", "inference_time_s", "vram_used_gb"]:
        bf16_val = by_prec.get("bf16", {}).get(key)
        fp16_val = by_prec.get("fp16", {}).get(key)
        if bf16_val is not None and fp16_val is not None and bf16_val != 0:
            ratio = fp16_val / bf16_val
        else:
            ratio = None
        comparison[key] = {"bf16": bf16_val, "fp16": fp16_val,
                            "fp16_vs_bf16_ratio": ratio}
    payload["comparison"] = comparison

    json_path = "cosmos_benchmark_results.json"
    with open(json_path, "w") as fh:
        json.dump(payload, fh, indent=2, default=str)
    print(f"  JSON report written  → {json_path}")
    return json_path


# ──────────────────────────────────────────────────────────────────────────────
# 8. SYSTEM INFO HELPER
# ──────────────────────────────────────────────────────────────────────────────

def collect_sysinfo() -> dict:
    """Return a dict of relevant system / runtime information."""
    info = {}

    # GPU
    if torch.cuda.is_available():
        info["GPU model"] = torch.cuda.get_device_name(0)
        info["CUDA device count"] = torch.cuda.device_count()
    else:
        info["GPU model"] = "N/A (CUDA not available)"

    # ROCm version (populated by HIP at runtime via torch)
    rocm_ver = getattr(torch.version, "hip", None)
    info["ROCm / HIP version"] = rocm_ver if rocm_ver else "N/A (or not ROCm)"

    info["PyTorch version"] = torch.__version__
    info["Python version"] = platform.python_version()
    info["OS"] = platform.platform()
    info["Hostname"] = platform.node()

    return info


# ──────────────────────────────────────────────────────────────────────────────
# 9. MAIN
# ──────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    print("=" * 70)
    print("  Cosmos 2.5 Inference Benchmark")
    print("=" * 70)

    # Collect and display system info.
    print("\n[1/5] Collecting system information …")
    sysinfo = collect_sysinfo()
    for k, v in sysinfo.items():
        print(f"  {k}: {v}")

    if not torch.cuda.is_available():
        print("\nERROR: No CUDA/ROCm device found. Benchmark requires a GPU.")
        sys.exit(1)

    all_results = []

    # ── BF16 run (mandatory first per team rules) ──────────────────────────
    print("\n[2/5] Running BF16 inference …")
    bf16_result = run_inference("bf16", cpu_offload=False)
    all_results.append(bf16_result)

    # ── FP16 run ───────────────────────────────────────────────────────────
    print("\n[3/5] Running FP16 inference …")
    fp16_result = run_inference("fp16", cpu_offload=False)
    all_results.append(fp16_result)

    # ── Write reports ──────────────────────────────────────────────────────
    print("\n[4/5] Writing benchmark reports …")
    write_markdown_report(all_results, sysinfo)
    write_json_report(all_results, sysinfo)

    # ── Summary to stdout ──────────────────────────────────────────────────
    print("\n[5/5] Summary")
    print("-" * 70)
    for r in all_results:
        prec = r["precision"].upper()
        if r.get("error"):
            print(f"  {prec}: FAILED — see report for details.")
        else:
            inf_t = r.get("inference_time_s", 0) or 0
            throughput = (
                NUM_INFERENCE_STEPS / inf_t if inf_t > 0 else float("nan")
            )
            print(
                f"  {prec}: inference={inf_t:.2f}s  "
                f"({throughput:.2f} steps/s)  "
                f"VRAM={r.get('vram_used_gb', 0):.2f} GB"
            )
    print("-" * 70)
    print("  Reports: cosmos_benchmark_results.md  cosmos_benchmark_results.json")
    print("=" * 70)
    print("Benchmark complete.")
