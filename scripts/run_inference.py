#!/usr/bin/env python3
"""
run_inference.py — End-to-end inference script for Cosmos-2.5 Predict Base
==========================================================================
Runs a single image-to-video inference pass, captures wall-clock timing for
four distinct phases, and writes results + a JSON timing report.

Usage
-----
    python scripts/run_inference.py \
        --model-dir  /models/cosmos2.5 \
        --image      assets/sample_input.png \
        --output-dir results/ \
        --precision  fp16 \
        --num-frames 25 \
        --num-steps  35 \
        --seed       42
"""

import argparse
import json
import os
import sys
import time
import warnings
from datetime import datetime
from pathlib import Path

import torch


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def gpu_sync() -> float:
    """Synchronise the CUDA / ROCm device then return a high-resolution wall
    clock timestamp (seconds).  Falls back gracefully when no GPU is present.
    """
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    return time.perf_counter()


def get_system_info() -> dict:
    """Collect PyTorch / ROCm / GPU metadata for the timing report."""
    info: dict = {
        "torch_version": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
        "device_count": torch.cuda.device_count() if torch.cuda.is_available() else 0,
    }

    if torch.cuda.is_available():
        info["current_device"] = torch.cuda.current_device()
        info["device_name"] = torch.cuda.get_device_name(0)

        # ROCm detection — torch builds against HIP expose this attribute
        if hasattr(torch.version, "hip") and torch.version.hip is not None:
            info["rocm_version"] = torch.version.hip
            info["backend"] = "ROCm/HIP"
        else:
            info["cuda_version"] = torch.version.cuda
            info["backend"] = "CUDA"

        props = torch.cuda.get_device_properties(0)
        info["total_memory_gb"] = round(props.total_memory / (1024 ** 3), 2)
    else:
        info["backend"] = "CPU"

    return info


# ---------------------------------------------------------------------------
# Core inference
# ---------------------------------------------------------------------------

def run_inference(
    model_dir: str,
    image_path: str,
    output_dir: str,
    precision: str = "fp16",
    num_frames: int = 25,
    num_steps: int = 35,
    seed: int = 42,
) -> dict:
    """Execute one image-to-video inference pass and return a timing report.

    Parameters
    ----------
    model_dir:   Path to the directory that contains ``model_index.json``.
    image_path:  Path to the conditioning image (any PIL-readable format).
    output_dir:  Directory where the output MP4 and JSON report are written.
    precision:   ``"fp16"`` or ``"bf16"`` — dtype used during denoising.
    num_frames:  Number of video frames to generate.
    num_steps:   Number of denoising steps.
    seed:        RNG seed for reproducibility.

    Returns
    -------
    dict  Timing report (also written to disk as JSON).
    """
    # ------------------------------------------------------------------
    # Validate inputs before touching the GPU
    # ------------------------------------------------------------------
    image_path_obj = Path(image_path)
    if not image_path_obj.exists():
        print(f"[ERROR] Input image not found: {image_path}", file=sys.stderr)
        sys.exit(1)

    model_index = Path(model_dir) / "model_index.json"
    if not model_index.exists():
        print(
            f"[ERROR] model_index.json not found in model directory: {model_dir}",
            file=sys.stderr,
        )
        sys.exit(1)

    os.makedirs(output_dir, exist_ok=True)

    # ------------------------------------------------------------------
    # Lazy imports (after validation so errors surface quickly)
    # ------------------------------------------------------------------
    from diffusers import Cosmos2_5_PredictBasePipeline
    from diffusers.utils import export_to_video
    from PIL import Image

    system_info = get_system_info()
    device = "cuda" if torch.cuda.is_available() else "cpu"

    step_times: list[float] = []
    timing: dict = {
        "precision": precision,
        "num_frames": num_frames,
        "num_steps": num_steps,
        "seed": seed,
        "system": system_info,
    }

    # ==================================================================
    # Phase 1 — Model loading
    # ==================================================================
    print(f"\n[Phase 1] Loading model from {model_dir!r} …")
    t0 = gpu_sync()

    pipe: Cosmos2_5_PredictBasePipeline = (
        Cosmos2_5_PredictBasePipeline.from_pretrained(
            model_dir,
            torch_dtype=torch.bfloat16,   # always load in BF16 natively
        )
    )

    if precision == "fp16":
        warnings.warn(
            "Casting model weights from BF16 → FP16.  "
            "BF16 is the native precision for Cosmos-2.5; FP16 may introduce "
            "numerical differences on some hardware.",
            UserWarning,
            stacklevel=2,
        )
        pipe = pipe.to(torch.float16)

    pipe = pipe.to(device)

    t1 = gpu_sync()
    timing["phase1_model_load_s"] = round(t1 - t0, 4)
    print(f"  ✓ Model loaded in {timing['phase1_model_load_s']:.2f}s")

    # ==================================================================
    # Phase 2 — Preprocessing
    # ==================================================================
    print("\n[Phase 2] Preprocessing input image …")
    t2 = gpu_sync()

    image = Image.open(image_path_obj).convert("RGB")
    image = image.resize((1280, 704), Image.LANCZOS)

    prompt = (
        "A high-quality, photorealistic video continuation of the scene, "
        "smooth motion, consistent lighting."
    )
    negative_prompt = (
        "blurry, low quality, artifacts, watermark, text, distorted."
    )
    generator = torch.Generator(device=device).manual_seed(seed)

    t3 = gpu_sync()
    timing["phase2_preprocessing_s"] = round(t3 - t2, 4)
    print(f"  ✓ Preprocessing done in {timing['phase2_preprocessing_s']:.4f}s")

    # ==================================================================
    # Phase 3 — Denoising loop
    # ==================================================================
    print(f"\n[Phase 3] Running denoising loop ({num_steps} steps, {precision}) …")

    def step_callback(pipe_cb, step_index: int, timestep, callback_kwargs: dict):
        """Record per-step wall-clock time (called after every denoising step)."""
        t_step = gpu_sync()
        step_times.append(t_step)
        if step_index % 5 == 0 or step_index == num_steps - 1:
            elapsed = t_step - t4  # t4 captured just before pipeline call
            print(f"    step {step_index + 1:>3}/{num_steps}  elapsed={elapsed:.2f}s")
        return callback_kwargs

    autocast_dtype = torch.float16 if precision == "fp16" else torch.bfloat16

    t4 = gpu_sync()
    with torch.autocast(device_type=device, dtype=autocast_dtype):
        output = pipe(
            image=image,
            prompt=prompt,
            negative_prompt=negative_prompt,
            num_frames=num_frames,
            num_inference_steps=num_steps,
            generator=generator,
            callback_on_step_end=step_callback,
            callback_on_step_end_tensor_inputs=["latents"],
        )
    t5 = gpu_sync()

    timing["phase3_denoising_s"] = round(t5 - t4, 4)
    timing["phase3_per_step_s"] = (
        [round(step_times[0] - t4, 4)]
        + [round(step_times[i] - step_times[i - 1], 4) for i in range(1, len(step_times))]
        if step_times
        else []
    )
    timing["phase3_avg_step_s"] = (
        round(sum(timing["phase3_per_step_s"]) / len(timing["phase3_per_step_s"]), 4)
        if timing["phase3_per_step_s"]
        else 0.0
    )
    print(
        f"  ✓ Denoising done in {timing['phase3_denoising_s']:.2f}s  "
        f"(avg {timing['phase3_avg_step_s']:.2f}s/step)"
    )

    # ==================================================================
    # Phase 4 — Postprocessing & save
    # ==================================================================
    print("\n[Phase 4] Postprocessing and saving output …")
    t6 = gpu_sync()

    frames = output.frames[0]  # list[PIL.Image]

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    video_filename = f"output_{precision}_{timestamp}.mp4"
    video_path = os.path.join(output_dir, video_filename)

    export_to_video(frames, video_path, fps=24)

    file_size_bytes = os.path.getsize(video_path)
    t7 = gpu_sync()

    timing["phase4_postprocessing_s"] = round(t7 - t6, 4)
    timing["output_video"] = video_path
    timing["output_file_size_bytes"] = file_size_bytes
    timing["output_file_size_mb"] = round(file_size_bytes / (1024 ** 2), 3)
    print(
        f"  ✓ Saved {timing['output_file_size_mb']:.2f} MB → {video_path}  "
        f"({timing['phase4_postprocessing_s']:.2f}s)"
    )

    # ------------------------------------------------------------------
    # Total wall-clock
    # ------------------------------------------------------------------
    timing["total_wall_clock_s"] = round(t7 - t0, 4)
    print(f"\n  Total wall-clock time: {timing['total_wall_clock_s']:.2f}s")

    # ------------------------------------------------------------------
    # GPU memory cleanup
    # ------------------------------------------------------------------
    del pipe
    torch.cuda.empty_cache()

    # ------------------------------------------------------------------
    # Write JSON timing report
    # ------------------------------------------------------------------
    json_filename = f"timing_{precision}_{timestamp}.json"
    json_path = os.path.join(output_dir, json_filename)
    with open(json_path, "w", encoding="utf-8") as fh:
        json.dump(timing, fh, indent=2)
    print(f"  Timing report → {json_path}\n")

    return timing


# ---------------------------------------------------------------------------
# CLI entry-point
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run Cosmos-2.5 Predict Base image-to-video inference.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--model-dir",
        required=True,
        help="Path to the pretrained model directory (must contain model_index.json).",
    )
    parser.add_argument(
        "--image",
        required=True,
        help="Path to the conditioning input image.",
    )
    parser.add_argument(
        "--output-dir",
        default="results",
        help="Directory where the output MP4 and timing JSON are saved.",
    )
    parser.add_argument(
        "--precision",
        choices=["fp16", "bf16"],
        default="fp16",
        help="Floating-point precision used during denoising (fp16 or bf16).",
    )
    parser.add_argument(
        "--num-frames",
        type=int,
        default=25,
        help="Number of video frames to generate.",
    )
    parser.add_argument(
        "--num-steps",
        type=int,
        default=35,
        help="Number of denoising steps.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for reproducibility.",
    )

    args = parser.parse_args()

    run_inference(
        model_dir=args.model_dir,
        image_path=args.image,
        output_dir=args.output_dir,
        precision=args.precision,
        num_frames=args.num_frames,
        num_steps=args.num_steps,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
