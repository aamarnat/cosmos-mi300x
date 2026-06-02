#!/usr/bin/env python3
"""Cosmos 2.5 Predict 14B inference benchmark for AMD Instinct MI300X (ROCm/HIP).

Benchmarks the ``nvidia/Cosmos-Predict2-14B-Video2World`` model loaded via
HuggingFace Diffusers, running BF16 first then FP16 on a single MI300X GPU.

Structure
---------
  1. Monkeypatch block  — MUST execute before any diffusers import
  2. Standard imports
  3. Constants & configuration
  4. Pipeline loading helper
  5. Per-step timing callback factory
  6. Input image helper
  7. Single-precision inference runner
  8. System-info collector
  9. Report writers  (Markdown + JSON)
 10. Main entry point
"""

# ==============================================================================
# 1. MONKEYPATCH BLOCK  (MUST be first — before ANY diffusers import)
#    Replaces CosmosSafetyChecker with a no-op class so that the safety-checker
#    model weights are never downloaded, loaded, or executed.
# ==============================================================================
import sys
import types


class _NoOpSafetyChecker:
    """Drop-in replacement for CosmosSafetyChecker — returns inputs unchanged."""

    def __init__(self, *args, **kwargs):
        pass  # accept and discard all constructor arguments

    def __call__(self, *args, **kwargs):
        # The real checker returns (images, has_nsfw_concept) — match that API.
        images = kwargs.get("images", args[0] if args else None)
        if images is not None:
            return images, [False] * (len(images) if hasattr(images, "__len__") else 1)
        return args, [False]

    def forward(self, *args, **kwargs):
        return self(*args, **kwargs)

    def to(self, *args, **kwargs):
        return self  # fluent interface — no-op

    def eval(self, *args, **kwargs):
        return self

    def check_text_safety(self, prompt: str) -> bool:
        return True

    def check_video_safety(self, frames) -> bool:
        return True

    @classmethod
    def from_pretrained(cls, *args, **kwargs):
        return cls()


def _make_fake_module(name: str) -> types.ModuleType:
    """Create a synthetic module that exports ``CosmosSafetyChecker`` as no-op."""
    mod = types.ModuleType(name)
    mod.CosmosSafetyChecker = _NoOpSafetyChecker  # type: ignore[attr-defined]
    return mod


# Patch every module path diffusers might use to import CosmosSafetyChecker.
for _mod_name in (
    "cosmos_guardrail",
    "diffusers.pipelines.cosmos.cosmos_guardrail",
    "diffusers.pipelines.cosmos_video.cosmos_guardrail",
    "diffusers.pipelines.cosmos_predict.cosmos_guardrail",
    "diffusers.pipelines.cosmos_predict2.cosmos_guardrail",
):
    sys.modules[_mod_name] = _make_fake_module(_mod_name)

print("[monkeypatch] CosmosSafetyChecker replaced with no-op across all known paths.")

# ==============================================================================
# 2. STANDARD IMPORTS  (diffusers imported only AFTER monkeypatch is live)
# ==============================================================================
import datetime
import json
import os
import platform
import time
import traceback

import imageio
import numpy as np
import torch
from PIL import Image

# Use the high-level auto-loader so the script works regardless of the exact
# internal pipeline class name that ships with a given diffusers version.
from diffusers import DiffusionPipeline

# ==============================================================================
# 3. CONSTANTS & CONFIGURATION
# ==============================================================================
MODEL_ID = "nvidia/Cosmos-Predict2-14B-Video2World"

NUM_FRAMES          = 25
HEIGHT              = 704
WIDTH               = 1280
NUM_INFERENCE_STEPS = 35
GUIDANCE_SCALE      = 7.0
SEED                = 42

POSITIVE_PROMPT = (
    "A red ball bouncing on a wooden table in a well-lit room, "
    "high quality, photorealistic, smooth motion"
)
NEGATIVE_PROMPT = "blurry, low quality, distorted, artifacts, static"

INPUT_IMAGE_PATH = "input_image.png"

# ==============================================================================
# 4. PIPELINE LOADING HELPER
# ==============================================================================


def load_pipeline(dtype: torch.dtype) -> tuple:
    """Load the Cosmos pipeline for *dtype* and return ``(pipe, load_time_s)``.

    Moves the full model to CUDA.  Uses ``torch.cuda.synchronize()`` before
    every timing measurement so that ROCm/HIP timings are accurate.
    """
    dtype_label = "BF16" if dtype == torch.bfloat16 else "FP16"
    print(f"  [{dtype_label}] Loading pipeline from '{MODEL_ID}' …")

    torch.cuda.synchronize()
    t0 = time.time()

    pipe = DiffusionPipeline.from_pretrained(
        MODEL_ID,
        torch_dtype=dtype,
    )
    pipe = pipe.to("cuda")

    torch.cuda.synchronize()
    load_time = time.time() - t0

    print(f"  [{dtype_label}] Pipeline loaded in {load_time:.2f} s")
    return pipe, load_time


# ==============================================================================
# 5. PER-STEP TIMING CALLBACK FACTORY
# ==============================================================================


def make_timing_callback(infer_start_time: list) -> tuple:
    """Return ``(step_times, callback_fn)`` for use with the pipeline.

    *infer_start_time* is a single-element list ``[float]`` that the caller
    populates with the synchronised wall-clock time immediately before calling
    ``pipe(…)``.  The callback uses it as the reference for step 0.

    The callback is passed to ``callback_on_step_end``.  It fires once after
    **each** completed denoising step and records that step's wall-clock
    duration.  ``torch.cuda.synchronize()`` is called before every
    ``time.time()`` to guarantee accuracy on ROCm/HIP.

    Design
    ------
    * ``_prev_time[0]`` starts as ``infer_start_time[0]`` (set by the caller
      just before pipeline invocation) so that the *very first* callback
      correctly measures step 0 from the true start of denoising.
    * Every subsequent callback measures the delta since the previous one.
    * Because ``callback_on_step_end`` fires for **every** step (including the
      last one), no manual "append the final step" fixup is needed.
    """
    step_times: list = []
    # Mutable container — written to by the closure.  Initialised to None;
    # the first callback invocation bootstraps it from *infer_start_time*.
    _prev_time: list = [None]

    def _callback(pipe, step_idx: int, timestep, callback_kwargs: dict) -> dict:
        torch.cuda.synchronize()
        now = time.time()

        # Bootstrap: the first callback fires after step 0 completes.
        if _prev_time[0] is None:
            _prev_time[0] = infer_start_time[0]

        step_times.append(now - _prev_time[0])
        _prev_time[0] = now

        if (step_idx + 1) % 5 == 0 or step_idx == 0:
            print(f"    step {step_idx + 1:>3d}/{NUM_INFERENCE_STEPS}  "
                  f"({step_times[-1]:.3f} s)")

        return callback_kwargs

    return step_times, _callback


# ==============================================================================
# 6. INPUT IMAGE HELPER
# ==============================================================================


def load_input_image(path: str = INPUT_IMAGE_PATH) -> tuple:
    """Load (or synthesise) the conditioning image; return ``(PIL.Image, prep_s)``.

    If the file exists it is resized to ``(WIDTH × HEIGHT)``.  Otherwise a solid
    grey fallback is created so the benchmark can always run standalone.
    """
    print(f"  Pre-processing input image from '{path}' …")
    torch.cuda.synchronize()
    t0 = time.time()

    if os.path.exists(path):
        img = Image.open(path).convert("RGB").resize((WIDTH, HEIGHT),
                                                      Image.LANCZOS)
        print(f"  Loaded existing image '{path}', resized to {WIDTH}×{HEIGHT}.")
    else:
        print(f"  WARNING: '{path}' not found — using solid-grey fallback image.")
        img = Image.new("RGB", (WIDTH, HEIGHT), color=(128, 128, 128))

    torch.cuda.synchronize()
    prep_time = time.time() - t0
    print(f"  Input image ready in {prep_time:.4f} s")
    return img, prep_time


# ==============================================================================
# 7. SINGLE-PRECISION INFERENCE RUNNER
# ==============================================================================


def run_inference(precision: str) -> dict:
    """Run a complete benchmark pass for *precision* (``'bf16'`` or ``'fp16'``).

    Steps performed
    ---------------
    a. Load pipeline → CUDA.
    b. Pre-process input image.
    c. Reset VRAM peak counters.
    d. Run pipeline with per-step timing callback.
    e. Capture peak VRAM.
    f. Decode frames; save MP4s (5 fps & 16 fps) and first/last PNGs.
    g. Delete pipeline and clear CUDA cache.

    Returns a results dict with all timing data and output file paths.
    """
    dtype       = torch.bfloat16 if precision == "bf16" else torch.float16
    dtype_label = precision.upper()

    results: dict = {
        "precision":        precision,
        "load_time_s":      None,
        "prep_time_s":      None,
        "inference_time_s": None,
        "save_time_s":      None,
        "step_times_s":     [],
        "vram_used_gb":     None,
        "vram_reserved_gb": None,
        "output_files":     [],
        "error":            None,
    }

    pipe = None
    try:
        # ── a. Load pipeline ───────────────────────────────────────────────
        pipe, load_time = load_pipeline(dtype)
        results["load_time_s"] = load_time

        # ── b. Input image ─────────────────────────────────────────────────
        input_image, prep_time = load_input_image()
        results["prep_time_s"] = prep_time

        # ── c. Reset VRAM peak stats ───────────────────────────────────────
        torch.cuda.reset_peak_memory_stats()

        # ── d. Build timing callback ───────────────────────────────────────
        # The start-time list is populated just before pipe() so the callback
        # can accurately measure step 0 from the true denoising start.
        infer_start_time: list = [0.0]
        step_times, timing_callback = make_timing_callback(infer_start_time)

        # ── e. Run inference ───────────────────────────────────────────────
        print(f"  [{dtype_label}] Starting inference  "
              f"({NUM_INFERENCE_STEPS} steps, {NUM_FRAMES} frames) …")

        generator = torch.Generator(device="cuda").manual_seed(SEED)

        torch.cuda.synchronize()
        t_infer_start = time.time()
        infer_start_time[0] = t_infer_start  # share with callback closure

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
        t_infer_end = time.time()

        inference_time = t_infer_end - t_infer_start
        print(f"  [{dtype_label}] Inference complete in {inference_time:.2f} s")

        results["inference_time_s"] = inference_time
        results["step_times_s"]     = list(step_times)

        # ── f. VRAM snapshot ───────────────────────────────────────────────
        vram_used     = torch.cuda.max_memory_allocated() / (1024 ** 3)
        vram_reserved = torch.cuda.memory_reserved()      / (1024 ** 3)
        results["vram_used_gb"]     = vram_used
        results["vram_reserved_gb"] = vram_reserved
        print(f"  [{dtype_label}] Peak VRAM  allocated={vram_used:.2f} GB  "
              f"reserved={vram_reserved:.2f} GB")

        # ── g. Decode frames ───────────────────────────────────────────────
        print(f"  [{dtype_label}] Decoding output frames …")
        raw_frames = output.frames

        if isinstance(raw_frames, torch.Tensor):
            # Shape may be (B, F, H, W, C) or (F, H, W, C)
            raw_frames = raw_frames.squeeze(0)
            frames_np = raw_frames.cpu().float().numpy()
            if frames_np.max() <= 1.0:
                frames_np = (frames_np * 255.0).clip(0, 255).astype(np.uint8)
            else:
                frames_np = frames_np.clip(0, 255).astype(np.uint8)
            pil_frames = [Image.fromarray(f) for f in frames_np]

        elif isinstance(raw_frames, (list, tuple)):
            # May be [[PIL, …]] (batch dimension) or [PIL, …]
            if raw_frames and isinstance(raw_frames[0], (list, tuple)):
                pil_frames = list(raw_frames[0])
            else:
                pil_frames = [
                    f if isinstance(f, Image.Image)
                    else Image.fromarray(np.array(f).astype(np.uint8))
                    for f in raw_frames
                ]
        else:
            raise TypeError(
                f"Unexpected output.frames type: {type(raw_frames)}"
            )

        if not pil_frames:
            raise ValueError("No frames decoded from pipeline output.")

        print(f"  [{dtype_label}] Decoded {len(pil_frames)} frames.")

        # ── h. Save output files ───────────────────────────────────────────
        print(f"  [{dtype_label}] Saving output files …")
        torch.cuda.synchronize()
        t_save_start = time.time()

        frames_np_list = [np.array(f, dtype=np.uint8) for f in pil_frames]

        first_png = f"cosmos_first_frame_{precision}.png"
        last_png  = f"cosmos_last_frame_{precision}.png"
        mp4_5fps  = f"cosmos_output_{precision}_5fps.mp4"
        mp4_16fps = f"cosmos_output_{precision}_16fps.mp4"

        # Save first and last frames as PNG
        pil_frames[0].save(first_png)
        pil_frames[-1].save(last_png)

        # Save videos using imageio (v2-compatible API works with imageio-ffmpeg)
        imageio.mimwrite(mp4_5fps,  frames_np_list, fps=5,  codec="libx264",
                         quality=8, macro_block_size=None)
        imageio.mimwrite(mp4_16fps, frames_np_list, fps=16, codec="libx264",
                         quality=8, macro_block_size=None)

        torch.cuda.synchronize()
        save_time = time.time() - t_save_start
        print(f"  [{dtype_label}] Files saved in {save_time:.2f} s")

        results["save_time_s"]  = save_time
        results["output_files"] = [first_png, last_png, mp4_5fps, mp4_16fps]
        for fname in results["output_files"]:
            print(f"    → {fname}")

    except Exception:
        error_msg = traceback.format_exc()
        print(f"  [{dtype_label}] ERROR:\n{error_msg}")
        results["error"] = error_msg

    finally:
        # ── i. Free VRAM unconditionally before next pass ──────────────────
        if pipe is not None:
            try:
                del pipe
            except Exception:
                pass
        torch.cuda.empty_cache()
        print(f"  [{dtype_label}] CUDA cache cleared.\n")

    return results


# ==============================================================================
# 8. SYSTEM-INFO COLLECTOR
# ==============================================================================


def collect_sysinfo() -> dict:
    """Return an ordered dict of host / runtime facts for the reports."""
    info: dict = {}

    if torch.cuda.is_available():
        info["GPU name"]         = torch.cuda.get_device_name(0)
        info["GPU count"]        = str(torch.cuda.device_count())
    else:
        info["GPU name"]         = "N/A (CUDA not available)"
        info["GPU count"]        = "0"

    rocm_ver = getattr(torch.version, "hip", None)
    info["ROCm version"]         = rocm_ver if rocm_ver else "N/A (not a ROCm build)"
    info["PyTorch version"]      = torch.__version__
    info["Python version"]       = platform.python_version()
    info["OS"]                   = platform.platform()
    info["Hostname"]             = platform.node()
    info["Model ID"]             = MODEL_ID
    info["Num inference steps"]  = str(NUM_INFERENCE_STEPS)
    info["Num frames"]           = str(NUM_FRAMES)
    info["Resolution"]           = f"{WIDTH}x{HEIGHT}"
    info["Guidance scale"]       = str(GUIDANCE_SCALE)
    info["Seed"]                 = str(SEED)

    return info


# ==============================================================================
# 9. REPORT WRITERS
# ==============================================================================


def _fmt(value, unit: str = "s", decimals: int = 3) -> str:
    """Format a number with unit, or return ``'N/A'`` if value is ``None``."""
    if value is None:
        return "N/A"
    return f"{value:.{decimals}f} {unit}"


# ------------------------------------------------------------------------------
# 9a. Markdown report
# ------------------------------------------------------------------------------


def write_markdown_report(all_results: list, sysinfo: dict) -> str:
    """Write ``cosmos_benchmark_results.md``; return the file path."""
    lines: list = []

    # Title & timestamp
    lines += [
        "# Cosmos 2.5 Predict 14B — Benchmark Results",
        "",
        f"_Generated: {datetime.datetime.utcnow().isoformat()} UTC_",
        "",
    ]

    # System information table
    lines += ["## System Information", ""]
    lines += ["| Key | Value |", "|-----|-------|"]
    for k, v in sysinfo.items():
        lines.append(f"| {k} | {v} |")
    lines.append("")

    # Per-dtype sections
    for r in all_results:
        prec = r["precision"].upper()
        lines += [f"## {prec} Run", ""]

        if r.get("error"):
            lines += [
                "**This run failed.**  Error details:",
                "",
                "```",
                r["error"],
                "```",
                "",
            ]
            continue

        # Summary table
        lines += ["### Timing & Memory Summary", ""]
        lines += ["| Metric | Value |", "|--------|-------|"]
        lines.append(f"| Pipeline load time       | {_fmt(r.get('load_time_s'))} |")
        lines.append(f"| Input preprocessing time | {_fmt(r.get('prep_time_s'))} |")
        lines.append(f"| Total inference time     | {_fmt(r.get('inference_time_s'))} |")
        lines.append(f"| File save time           | {_fmt(r.get('save_time_s'))} |")
        lines.append(f"| Peak VRAM allocated      | {_fmt(r.get('vram_used_gb'), 'GB', 2)} |")
        lines.append(f"| Peak VRAM reserved       | {_fmt(r.get('vram_reserved_gb'), 'GB', 2)} |")

        inf_t = r.get("inference_time_s")
        if inf_t and inf_t > 0:
            throughput = NUM_INFERENCE_STEPS / inf_t
            lines.append(f"| Throughput               | {throughput:.3f} steps/s |")

        lines.append("")

        # Per-step denoising times (all 35 steps)
        step_times = r.get("step_times_s", [])
        if step_times:
            lines += ["### Per-Step Denoising Times", ""]
            lines += ["| Step | Time (s) | Note |", "|------|----------|------|"]
            for idx, t in enumerate(step_times):
                note = "JIT warmup" if idx == 0 else ""
                lines.append(f"| {idx + 1:3d} | {t:.4f} | {note} |")
            lines.append("")

            jit_time = step_times[0]
            subsequent = step_times[1:]
            avg_subsequent = sum(subsequent) / len(subsequent) if subsequent else None

            lines.append(f"- **Step 1 (JIT warmup):** {jit_time:.4f} s")
            if avg_subsequent is not None:
                lines.append(
                    f"- **Average (steps 2–{len(step_times)}, excl. JIT):** "
                    f"{avg_subsequent:.4f} s"
                )
            lines.append("")

        # Output files
        out_files = r.get("output_files", [])
        if out_files:
            lines += ["### Output Files", ""]
            for fname in out_files:
                lines.append(f"- `{fname}`")
            lines.append("")

    # ── Side-by-side comparison table ────────────────────────────────────────
    lines += ["## BF16 vs FP16 Comparison", ""]
    headers = ["Metric", "BF16", "FP16"]
    lines.append("| " + " | ".join(headers) + " |")
    lines.append("|" + "|".join(["---"] * len(headers)) + "|")

    by_prec = {r["precision"]: r for r in all_results}

    comparison_rows = [
        ("Load time",       "load_time_s",      "s",  3),
        ("Preprocessing",   "prep_time_s",       "s",  3),
        ("Inference time",  "inference_time_s",  "s",  3),
        ("Save time",       "save_time_s",       "s",  3),
        ("VRAM used",       "vram_used_gb",      "GB", 2),
        ("VRAM reserved",   "vram_reserved_gb",  "GB", 2),
    ]
    for label, key, unit, dec in comparison_rows:
        bf16_val = _fmt(by_prec.get("bf16", {}).get(key), unit, dec)
        fp16_val = _fmt(by_prec.get("fp16", {}).get(key), unit, dec)
        lines.append(f"| {label} | {bf16_val} | {fp16_val} |")

    # Throughput row
    def _throughput(r_dict):
        t = r_dict.get("inference_time_s")
        return f"{NUM_INFERENCE_STEPS / t:.3f} steps/s" if t and t > 0 else "N/A"

    lines.append(
        f"| Throughput | {_throughput(by_prec.get('bf16', {}))} | "
        f"{_throughput(by_prec.get('fp16', {}))} |"
    )

    # Average step time (excl. JIT) comparison
    def _avg_step(r_dict):
        st = r_dict.get("step_times_s", [])
        if len(st) > 1:
            return f"{sum(st[1:]) / len(st[1:]):.4f} s"
        return "N/A"

    lines.append(
        f"| Avg step time (excl. JIT) | {_avg_step(by_prec.get('bf16', {}))} | "
        f"{_avg_step(by_prec.get('fp16', {}))} |"
    )
    lines.append("")

    # ── Errors & warnings ─────────────────────────────────────────────────────
    lines += ["## Errors & Warnings", ""]
    failed = [r for r in all_results if r.get("error")]
    if not failed:
        lines.append("_No errors encountered._")
    else:
        for r in failed:
            lines += [
                f"### {r['precision'].upper()} — Error",
                "",
                "```",
                r["error"],
                "```",
                "",
            ]
    lines.append("")

    report_path = "cosmos_benchmark_results.md"
    with open(report_path, "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")
    print(f"  Markdown report written → {report_path}")
    return report_path


# ------------------------------------------------------------------------------
# 9b. JSON report
# ------------------------------------------------------------------------------


def write_json_report(all_results: list, sysinfo: dict) -> str:
    """Write ``cosmos_benchmark_results.json``; return the file path."""
    runs = []
    for r in all_results:
        step_times  = r.get("step_times_s", [])
        jit_time    = step_times[0] if step_times else None
        subsequent  = step_times[1:] if len(step_times) > 1 else []
        avg_subs    = sum(subsequent) / len(subsequent) if subsequent else None

        inf_t       = r.get("inference_time_s")
        throughput  = (NUM_INFERENCE_STEPS / inf_t) if inf_t and inf_t > 0 else None

        runs.append({
            "precision":                  r["precision"],
            "load_time_s":                r.get("load_time_s"),
            "prep_time_s":                r.get("prep_time_s"),
            "inference_time_s":           r.get("inference_time_s"),
            "save_time_s":                r.get("save_time_s"),
            "step_times_s":               step_times,
            "step_count":                 len(step_times),
            "jit_warmup_step_time_s":     jit_time,
            "subsequent_steps_avg_s":     avg_subs,
            "throughput_steps_per_s":     throughput,
            "vram_used_gb":               r.get("vram_used_gb"),
            "vram_reserved_gb":           r.get("vram_reserved_gb"),
            "output_files":               r.get("output_files", []),
            "error":                      r.get("error"),
        })

    by_prec = {r["precision"]: r for r in all_results}
    comparison = {}
    for key in ("load_time_s", "inference_time_s", "vram_used_gb"):
        bf16_v = by_prec.get("bf16", {}).get(key)
        fp16_v = by_prec.get("fp16", {}).get(key)
        ratio  = (fp16_v / bf16_v) if (bf16_v and fp16_v and bf16_v != 0) else None
        comparison[key] = {"bf16": bf16_v, "fp16": fp16_v,
                           "fp16_vs_bf16_ratio": ratio}

    payload = {
        "generated_at_utc": datetime.datetime.utcnow().isoformat(),
        "system_info":       sysinfo,
        "benchmark_config": {
            "model_id":             MODEL_ID,
            "num_frames":           NUM_FRAMES,
            "height":               HEIGHT,
            "width":                WIDTH,
            "num_inference_steps":  NUM_INFERENCE_STEPS,
            "guidance_scale":       GUIDANCE_SCALE,
            "seed":                 SEED,
            "positive_prompt":      POSITIVE_PROMPT,
            "negative_prompt":      NEGATIVE_PROMPT,
        },
        "runs":       runs,
        "comparison": comparison,
    }

    json_path = "cosmos_benchmark_results.json"
    with open(json_path, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2, default=str)
    print(f"  JSON report written  → {json_path}")
    return json_path


# ==============================================================================
# 10. MAIN ENTRY POINT
# ==============================================================================


def main() -> None:
    """Run the full Cosmos 2.5 Predict 14B benchmark: BF16 first, then FP16."""
    print("=" * 72)
    print("  Cosmos 2.5 Predict 14B — AMD Instinct MI300X Benchmark")
    print("=" * 72)

    # ── Step 1: System info ───────────────────────────────────────────────────
    print("\n[1/5] Collecting system information …")
    sysinfo = collect_sysinfo()
    for k, v in sysinfo.items():
        print(f"  {k}: {v}")

    if not torch.cuda.is_available():
        print("\nFATAL: No CUDA/ROCm device detected.  A GPU is required.")
        sys.exit(1)

    all_results: list = []

    # ── Step 2: BF16 run  (team rule: BF16 MUST be first) ────────────────────
    print("\n[2/5] ── BF16 Inference Run ──────────────────────────────────────")
    bf16_result = run_inference("bf16")
    all_results.append(bf16_result)

    # ── Step 3: FP16 run ──────────────────────────────────────────────────────
    print("\n[3/5] ── FP16 Inference Run ──────────────────────────────────────")
    fp16_result = run_inference("fp16")
    all_results.append(fp16_result)

    # ── Step 4: Write reports ─────────────────────────────────────────────────
    print("\n[4/5] Writing benchmark reports …")
    write_markdown_report(all_results, sysinfo)
    write_json_report(all_results, sysinfo)

    # ── Step 5: Print summary ─────────────────────────────────────────────────
    print("\n[5/5] Results Summary")
    print("-" * 72)
    print(f"  {'Precision':<12} {'Inference (s)':<16} {'Throughput':<18} "
          f"{'Avg Step (s)':<14} {'VRAM used'}")
    print(f"  {'-'*10:<12} {'-'*13:<16} {'-'*16:<18} "
          f"{'-'*12:<14} {'-'*10}")
    for r in all_results:
        prec = r["precision"].upper()
        if r.get("error"):
            print(f"  {prec:<12} FAILED — see cosmos_benchmark_results.md for details")
            continue
        inf_t = r.get("inference_time_s") or 0.0
        tput  = f"{NUM_INFERENCE_STEPS / inf_t:.3f} steps/s" if inf_t > 0 else "N/A"
        vram  = f"{r.get('vram_used_gb', 0.0):.2f} GB"

        st = r.get("step_times_s", [])
        avg_step = f"{sum(st[1:]) / len(st[1:]):.4f}" if len(st) > 1 else "N/A"

        print(f"  {prec:<12} {inf_t:<16.3f} {tput:<18} {avg_step:<14} {vram}")
    print("-" * 72)
    print("  Output reports:")
    print("    cosmos_benchmark_results.md")
    print("    cosmos_benchmark_results.json")
    print("=" * 72)
    print("Benchmark complete.")


if __name__ == "__main__":
    main()
