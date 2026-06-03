#!/usr/bin/env python3
"""
run_inference.py — End-to-end inference script for Cosmos-2.5 Predict Base
==========================================================================
Runs a 4-phase timed image-to-video inference pipeline and writes results
plus a JSON timing report to disk.

Usage
-----
    python scripts/run_inference.py \
        --model-dir  /models/cosmos2.5 \
        --image      assets/sample_input.png \
        --output-dir outputs/ \
        --precision  bf16 \
        --num-frames 25 \
        --num-steps  35 \
        --seed       42
"""

# ── Section 1: Imports and helpers ────────────────────────────────────────
import os
import sys
import json
import time
import argparse
import datetime
from pathlib import Path

import torch
from PIL import Image
from diffusers import Cosmos2_5_PredictBasePipeline
from diffusers.utils import export_to_video


def gpu_sync() -> float:
    """Synchronize the CUDA device and return a high-resolution timestamp."""
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    return time.perf_counter()


def get_system_info() -> dict:
    """Return a dict with pytorch_version, cuda_version, gpu_name, gpu_memory_gb."""
    info: dict = {"pytorch_version": torch.__version__}
    if hasattr(torch.version, "hip") and torch.version.hip is not None:
        info["cuda_version"] = torch.version.hip
    else:
        info["cuda_version"] = torch.version.cuda
    if torch.cuda.is_available():
        info["gpu_name"] = torch.cuda.get_device_name(0)
        props = torch.cuda.get_device_properties(0)
        info["gpu_memory_gb"] = round(props.total_memory / (1024 ** 3), 2)
    else:
        info["gpu_name"] = "N/A"
        info["gpu_memory_gb"] = 0.0
    return info


# ── Section 3: Core inference function ────────────────────────────────────

def run_inference(args) -> dict:
    """Execute one image-to-video inference pass with 4 timed phases.

    Parameters
    ----------
    args : argparse.Namespace
        Parsed CLI arguments with model_dir, image, output_dir, precision,
        num_frames, num_steps, and seed.

    Returns
    -------
    dict
        Timing report (also written to disk as JSON).
    """

    # ── Section 2: Defensive pre-flight checks ───────────────────────────
    if not os.path.exists(args.image):
        sys.exit(f"ERROR: Input image not found: {args.image}")

    model_index_path = os.path.join(args.model_dir, "model_index.json")
    if not os.path.exists(model_index_path):
        sys.exit(
            f"ERROR: Model weights not found — missing model_index.json in {args.model_dir}"
        )

    os.makedirs(args.output_dir, exist_ok=True)

    system_info = get_system_info()
    step_times: list = []

    # ==================================================================
    # Phase 1 — Model Loading
    # ==================================================================
    print(f"\n{'='*60}")
    print(f"[Phase 1] Loading model from {args.model_dir!r} ...")
    print(f"{'='*60}")

    t0 = gpu_sync()

    pipe = Cosmos2_5_PredictBasePipeline.from_pretrained(
        args.model_dir,
        torch_dtype=torch.bfloat16,
    )
    pipe = pipe.to("cuda")

    if args.precision == "fp16":
        print(
            "  WARNING: BF16 weights are being cast to FP16. "
            "BF16 is the native precision for Cosmos-2.5; FP16 may introduce "
            "numerical differences on some hardware."
        )
        pipe = pipe.to(torch.float16)
    elif args.precision == "bf16":
        print("  Pipeline is running in native BF16 precision.")
    else:
        sys.exit(f"ERROR: Unsupported precision: {args.precision}")

    t1 = gpu_sync()
    phase1_model_load_s = t1 - t0
    print(f"  ✓ Model loaded in {phase1_model_load_s:.2f}s")

    # ==================================================================
    # Phase 2 — Preprocessing
    # ==================================================================
    print(f"\n{'='*60}")
    print("[Phase 2] Preprocessing input image ...")
    print(f"{'='*60}")

    t2 = gpu_sync()

    image = Image.open(args.image).convert("RGB")
    image = image.resize((1280, 704), Image.LANCZOS)
    print(f"  Image resized to {image.size}")

    prompt = "Animate this image with natural motion"
    negative_prompt = "worst quality, blurry, jittery"

    generator = torch.Generator(device="cuda").manual_seed(args.seed)
    print(f"  Prompt: {prompt!r}")
    print(f"  Negative prompt: {negative_prompt!r}")
    print(f"  Seed: {args.seed}")

    t3 = gpu_sync()
    phase2_preprocess_s = t3 - t2
    print(f"  ✓ Preprocessing done in {phase2_preprocess_s:.4f}s")

    # ==================================================================
    # Phase 3 — Denoising
    # ==================================================================
    print(f"\n{'='*60}")
    print(
        f"[Phase 3] Running denoising loop "
        f"({args.num_steps} steps, {args.precision}) ..."
    )
    print(f"{'='*60}")

    # Record the wall-clock time at the start of denoising so the callback
    # can compute per-step deltas relative to it.
    _step_ref_time: list = []  # mutable container for closure

    def step_callback(pipe_obj, step_index, timestep, callback_kwargs):
        """Record per-step wall-clock time."""
        t_now = gpu_sync()
        step_times.append(t_now)
        # Print progress every 5 steps and on the last step
        if step_index % 5 == 0 or step_index == args.num_steps - 1:
            if _step_ref_time:
                elapsed = t_now - _step_ref_time[0]
            else:
                elapsed = 0.0
            print(
                f"    step {step_index + 1:>3}/{args.num_steps}  "
                f"elapsed={elapsed:.2f}s"
            )
        return callback_kwargs

    autocast_dtype = torch.float16 if args.precision == "fp16" else torch.bfloat16

    t4 = gpu_sync()
    _step_ref_time.append(t4)

    with torch.autocast("cuda", dtype=autocast_dtype):
        output = pipe(
            image=image,
            prompt=prompt,
            negative_prompt=negative_prompt,
            num_frames=args.num_frames,
            num_inference_steps=args.num_steps,
            generator=generator,
            callback_on_step_end=step_callback,
        )

    t5 = gpu_sync()
    phase3_denoise_s = t5 - t4

    # Compute per-step deltas
    per_step_times: list = []
    if step_times:
        per_step_times.append(round(step_times[0] - t4, 4))
        for i in range(1, len(step_times)):
            per_step_times.append(round(step_times[i] - step_times[i - 1], 4))

    avg_step_s = (
        round(sum(per_step_times) / len(per_step_times), 4)
        if per_step_times
        else 0.0
    )
    print(
        f"  ✓ Denoising done in {phase3_denoise_s:.2f}s  "
        f"(avg {avg_step_s:.2f}s/step)"
    )

    # ==================================================================
    # Phase 4 — Postprocessing & Validation
    # ==================================================================
    print(f"\n{'='*60}")
    print("[Phase 4] Postprocessing and saving output ...")
    print(f"{'='*60}")

    t6 = gpu_sync()

    frames = output.frames[0]

    # ── Output Validation ─────────────────────────────────────────────
    if not isinstance(frames, list):
        print(
            f"  WARNING: Expected frames to be a list, got {type(frames).__name__}"
        )
    elif len(frames) != args.num_frames:
        print(
            f"  WARNING: Frame count mismatch — expected {args.num_frames}, "
            f"got {len(frames)}"
        )
    else:
        print(f"  Frame count OK: {len(frames)}")

    # Validate the first frame's type and pixel value range
    if frames:
        first_frame = frames[0]
        if isinstance(first_frame, Image.Image):
            print(f"  First frame is a PIL Image, size={first_frame.size}")
        else:
            import numpy as np

            if isinstance(first_frame, np.ndarray):
                if first_frame.ndim != 3:
                    print(
                        f"  WARNING: First frame ndim={first_frame.ndim}, "
                        f"expected 3 (H, W, C)"
                    )
                else:
                    print(
                        f"  First frame shape: {first_frame.shape}, "
                        f"dtype: {first_frame.dtype}"
                    )
                if first_frame.dtype == np.uint8:
                    vmin, vmax = first_frame.min(), first_frame.max()
                    if vmin < 0 or vmax > 255:
                        print(
                            f"  WARNING: uint8 pixel values outside [0,255]: "
                            f"min={vmin}, max={vmax}"
                        )
                elif np.issubdtype(first_frame.dtype, np.floating):
                    vmin, vmax = first_frame.min(), first_frame.max()
                    if vmin < 0.0 or vmax > 1.0:
                        print(
                            f"  WARNING: float pixel values outside [0.0,1.0]: "
                            f"min={vmin:.4f}, max={vmax:.4f}"
                        )
            else:
                print(
                    f"  WARNING: First frame type={type(first_frame).__name__}, "
                    f"expected PIL.Image or numpy array"
                )

    # Save video
    video_path = os.path.join(args.output_dir, f"output_{args.precision}.mp4")
    export_to_video(frames, video_path, fps=24)

    file_size_mb = os.path.getsize(video_path) / (1024 * 1024)
    print(f"  Saved {file_size_mb:.2f} MB → {video_path}")

    t7 = gpu_sync()
    phase4_postprocess_s = t7 - t6
    print(f"  ✓ Postprocessing done in {phase4_postprocess_s:.2f}s")

    # ── Section 4: GPU cleanup ────────────────────────────────────────
    mem_before = torch.cuda.memory_allocated(0) / (1024 ** 2)
    del pipe
    torch.cuda.empty_cache()
    mem_after = torch.cuda.memory_allocated(0) / (1024 ** 2)
    print(
        f"\n  GPU memory freed: {mem_before - mem_after:.1f} MB "
        f"(allocated: {mem_before:.1f} → {mem_after:.1f} MB)"
    )

    # ── Section 5: Results assembly and JSON output ───────────────────
    total_time_s = (
        phase1_model_load_s
        + phase2_preprocess_s
        + phase3_denoise_s
        + phase4_postprocess_s
    )

    results = {
        "phase1_model_load_s": round(phase1_model_load_s, 4),
        "phase2_preprocess_s": round(phase2_preprocess_s, 4),
        "phase3_denoise_s": round(phase3_denoise_s, 4),
        "phase4_postprocess_s": round(phase4_postprocess_s, 4),
        "step_times": per_step_times,
        "total_time_s": round(total_time_s, 4),
        "num_frames": args.num_frames,
        "num_steps": args.num_steps,
        "precision": args.precision,
        "seed": args.seed,
        "video_path": video_path,
        "file_size_mb": round(file_size_mb, 3),
        "system_info": system_info,
    }

    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    json_path = os.path.join(
        args.output_dir, f"timing_{args.precision}_{timestamp}.json"
    )
    with open(json_path, "w", encoding="utf-8") as fh:
        json.dump(results, fh, indent=2)
    print(f"  Timing report → {json_path}")

    # Print summary table
    print(f"\n{'='*60}")
    print("  TIMING SUMMARY")
    print(f"{'='*60}")
    print(f"  Phase 1 — Model Loading:    {results['phase1_model_load_s']:>8.2f}s")
    print(f"  Phase 2 — Preprocessing:    {results['phase2_preprocess_s']:>8.4f}s")
    print(f"  Phase 3 — Denoising:        {results['phase3_denoise_s']:>8.2f}s")
    print(f"  Phase 4 — Postprocessing:   {results['phase4_postprocess_s']:>8.2f}s")
    print(f"  {'─'*40}")
    print(f"  Total:                      {results['total_time_s']:>8.2f}s")
    print(f"{'='*60}\n")

    return results


# ── Section 6: main() with argparse ──────────────────────────────────────

def main() -> None:
    """Parse CLI arguments and launch inference."""
    parser = argparse.ArgumentParser(
        description="Run Cosmos-2.5 Predict Base image-to-video inference.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--model-dir",
        required=True,
        type=str,
        help="Path to the pretrained model directory (must contain model_index.json).",
    )
    parser.add_argument(
        "--image",
        required=True,
        type=str,
        help="Path to the conditioning input image.",
    )
    parser.add_argument(
        "--output-dir",
        default="outputs",
        type=str,
        help="Directory where the output MP4 and timing JSON are saved.",
    )
    parser.add_argument(
        "--precision",
        choices=["fp16", "bf16"],
        default="bf16",
        type=str,
        help="Floating-point precision used during denoising (fp16 or bf16).",
    )
    parser.add_argument(
        "--num-frames",
        default=25,
        type=int,
        help="Number of video frames to generate.",
    )
    parser.add_argument(
        "--num-steps",
        default=35,
        type=int,
        help="Number of denoising steps.",
    )
    parser.add_argument(
        "--seed",
        default=42,
        type=int,
        help="Random seed for reproducibility.",
    )

    args = parser.parse_args()
    run_inference(args)


# ── Section 7 ─────────────────────────────────────────────────────────────

if __name__ == "__main__":
    main()
