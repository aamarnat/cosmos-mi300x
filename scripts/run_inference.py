#!/usr/bin/env python3
"""
Core inference script for Cosmos-Predict2.5 image-to-video generation on AMD ROCm.

Measures four timed phases:
  1. model_loading   – pipeline instantiation and device placement
  2. preprocessing   – image open + resize
  3. denoising       – repeated pipeline runs (mean ± stddev)
  4. postprocessing  – frame PNG export + MP4 assembly

Results are written to outputs/timing_{precision}.json and a summary table is
printed to stdout.  The script exits with code 0 on success or 1 on validation
failure.
"""

import cosmos_rocm_patches  # noqa: F401  — must precede all torch/diffusers imports

import argparse
import json
import math
import os
import sys
import time
from contextlib import contextmanager
from pathlib import Path

import imageio
import numpy as np
import torch
from diffusers import Cosmos2_5_PredictBasePipeline
from PIL import Image


# ---------------------------------------------------------------------------
# Timer
# ---------------------------------------------------------------------------

class Timer:
    """Collects named wall-clock measurements with GPU synchronisation."""

    def __init__(self) -> None:
        self._measurements: dict[str, float] = {}
        self._run_lists: dict[str, list[float]] = {}

    @contextmanager
    def measure(self, name: str):
        """Context manager that GPU-syncs before reading the clock on entry AND exit."""
        torch.cuda.synchronize()
        t_start = time.perf_counter()
        try:
            yield
        finally:
            torch.cuda.synchronize()
            elapsed = time.perf_counter() - t_start
            self._measurements[name] = elapsed

    def record(self, name: str, value: float) -> None:
        """Append *value* to a named list (used for per-run denoising times)."""
        self._run_lists.setdefault(name, []).append(value)

    def get(self, name: str) -> float:
        return self._measurements.get(name, float("nan"))

    def get_list(self, name: str) -> list[float]:
        return self._run_lists.get(name, [])


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Run Cosmos-Predict2.5 image-to-video inference and collect timing data.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument(
        "--precision",
        choices=["bf16", "fp16"],
        default="bf16",
        help="Floating-point precision for the entire pipeline.",
    )
    p.add_argument(
        "--model-path",
        default=None,
        dest="model_path",
        help=(
            "Local path or HuggingFace Hub model ID.  "
            "Defaults to 'nvidia/Cosmos-Predict2.5-14B'."
        ),
    )
    p.add_argument(
        "--output-dir",
        default="outputs",
        dest="output_dir",
        help="Root directory for all outputs.",
    )
    p.add_argument(
        "--num-steps",
        type=int,
        default=35,
        dest="num_steps",
        help="Number of denoising steps per inference run.",
    )
    p.add_argument(
        "--num-frames",
        type=int,
        default=24,
        dest="num_frames",
        help="Number of video frames to generate.",
    )
    p.add_argument(
        "--num-runs",
        type=int,
        default=3,
        dest="num_runs",
        help="Number of denoising runs used to compute mean ± stddev.",
    )
    p.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Base RNG seed.  Run i uses seed = base + i.",
    )
    p.add_argument(
        "--input-image",
        default="inputs/ball_on_table.png",
        dest="input_image",
        help="Path to the conditioning image.",
    )
    return p


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def resolve_dtype(precision: str) -> torch.dtype:
    """Return the torch dtype corresponding to the precision string."""
    return torch.bfloat16 if precision == "bf16" else torch.float16


def open_and_resize(path: str) -> Image.Image:
    """Open *path* as an RGB PIL image and resize to 1280×704 if necessary."""
    img = Image.open(path).convert("RGB")
    target = (1280, 704)  # (width, height)
    if img.size != target:
        img = img.resize(target, Image.LANCZOS)
    return img


def peak_vram_gb() -> float:
    """Return peak allocated VRAM in GiB for cuda:0."""
    return torch.cuda.max_memory_allocated(device="cuda:0") / (1024 ** 3)


def validate_output(output, num_frames: int) -> tuple[bool, str]:
    """
    Validate that *output* contains the expected number of frames at the
    correct spatial dimensions (W=1280, H=704, C=3).

    Returns (ok, error_message).
    """
    try:
        frames = output.frames[0]
    except (AttributeError, IndexError) as exc:
        return False, f"Cannot access output.frames[0]: {exc}"

    if len(frames) != num_frames:
        return (
            False,
            f"Expected {num_frames} frames, got {len(frames)}.",
        )

    for idx, frame in enumerate(frames):
        if isinstance(frame, Image.Image):
            w, h = frame.size
            channels = len(frame.getbands())
        else:
            # numpy / torch tensor assumed to be (H, W, C)
            arr = np.asarray(frame)
            if arr.ndim != 3:
                return False, f"Frame {idx} has unexpected ndim {arr.ndim}."
            h, w, channels = arr.shape

        if (w, h) != (1280, 704):
            return (
                False,
                f"Frame {idx} has size ({w}, {h}), expected (1280, 704).",
            )
        if channels != 3:
            return (
                False,
                f"Frame {idx} has {channels} channels, expected 3.",
            )

    return True, ""


def frames_to_numpy(frames) -> list[np.ndarray]:
    """Convert a list of PIL Images (or arrays) to uint8 numpy arrays."""
    result = []
    for frame in frames:
        if isinstance(frame, Image.Image):
            result.append(np.asarray(frame))
        else:
            arr = np.asarray(frame)
            if arr.dtype != np.uint8:
                arr = (arr * 255).clip(0, 255).astype(np.uint8)
            result.append(arr)
    return result


def print_summary(
    timer: Timer,
    precision: str,
    num_runs: int,
    d_mean: float,
    d_std: float,
    vram_gb: float,
) -> None:
    """Print a formatted summary table of all timing phases."""
    col_w = 22
    val_w = 12

    sep = "+" + "-" * (col_w + 2) + "+" + "-" * (val_w + 2) + "+"
    header = f"| {'Phase':<{col_w}} | {'Time (s)':>{val_w}} |"

    print()
    print("=" * (len(sep)))
    print("  Inference Timing Summary")
    print("=" * (len(sep)))
    print(sep)
    print(header)
    print(sep)

    phases = [
        ("model_loading",   timer.get("model_loading")),
        ("preprocessing",   timer.get("preprocessing")),
        (f"denoising (mean, n={num_runs})", d_mean),
        ("denoising stddev",  d_std),
        ("postprocessing",  timer.get("postprocessing")),
        ("total",           timer.get("total")),
    ]

    for label, value in phases:
        print(f"| {label:<{col_w}} | {value:>{val_w}.3f} |")

    print(sep)
    print(f"| {'Peak VRAM (GiB)':<{col_w}} | {vram_gb:>{val_w}.2f} |")
    print(f"| {'Precision':<{col_w}} | {precision:>{val_w}} |")
    print(sep)
    print()


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> int:
    args = build_parser().parse_args()

    # Resolve model ID
    model_id = args.model_path or "nvidia/Cosmos-Predict2.5-14B"

    # Precision — single dtype used throughout; never mixed
    dtype = resolve_dtype(args.precision)
    if args.precision == "fp16":
        print(
            "[WARNING] fp16 selected.  Cosmos-Predict2.5 was trained with bfloat16; "
            "fp16 may produce numerical instability or degraded quality."
        )

    # Output paths
    output_dir = Path(args.output_dir)
    frames_dir = output_dir / f"frames_{args.precision}"
    output_dir.mkdir(parents=True, exist_ok=True)
    frames_dir.mkdir(parents=True, exist_ok=True)

    timer = Timer()
    denoising_times: list[float] = []
    vram_after_runs: list[float] = []

    # ------------------------------------------------------------------
    # Phase 1 – model_loading
    # ------------------------------------------------------------------
    print(f"[1/4] Loading model: {model_id}  (dtype={dtype})")

    with timer.measure("model_loading"):
        pipe = Cosmos2_5_PredictBasePipeline.from_pretrained(
            model_id,
            torch_dtype=dtype,
            attn_implementation="sdpa",
        )
        pipe = pipe.to("cuda:0")

    print(f"      model_loading: {timer.get('model_loading'):.2f}s")

    # ------------------------------------------------------------------
    # Phase 2 – preprocessing
    # ------------------------------------------------------------------
    print(f"[2/4] Preprocessing input image: {args.input_image}")

    with timer.measure("preprocessing"):
        img = open_and_resize(args.input_image)

    print(f"      preprocessing: {timer.get('preprocessing'):.3f}s  "
          f"(image size: {img.size[0]}×{img.size[1]})")

    # ------------------------------------------------------------------
    # Phase 3 – denoising  (repeated num_runs times)
    # ------------------------------------------------------------------
    print(f"[3/4] Denoising — {args.num_runs} run(s), "
          f"{args.num_steps} steps, {args.num_frames} frames")

    # Reset peak VRAM counters before the first denoising run
    torch.cuda.reset_peak_memory_stats(device="cuda:0")

    last_output = None
    for i in range(args.num_runs):
        generator = torch.Generator(device="cuda:0").manual_seed(args.seed + i)

        # Fine-grained timing with explicit GPU sync on both sides
        torch.cuda.synchronize()
        t0 = time.perf_counter()

        output = pipe(
            image=img,
            num_frames=args.num_frames,
            num_inference_steps=args.num_steps,
            generator=generator,
            height=704,
            width=1280,
        )

        torch.cuda.synchronize()
        t1 = time.perf_counter()

        run_time = t1 - t0
        denoising_times.append(run_time)
        vram_after_runs.append(peak_vram_gb())
        last_output = output

        print(f"      run {i + 1}/{args.num_runs}: {run_time:.2f}s  "
              f"(peak VRAM so far: {vram_after_runs[-1]:.2f} GiB)")

    d_arr = np.array(denoising_times)
    d_mean = float(d_arr.mean())
    d_std = float(d_arr.std()) if len(d_arr) > 1 else 0.0
    peak_vram = vram_after_runs[-1]

    print(f"      Denoising: {d_mean:.2f} ± {d_std:.2f}s (over {args.num_runs} runs)")

    # --- Validation (mandatory before reporting) ---
    print("      Validating last run output …")
    ok, err_msg = validate_output(last_output, args.num_frames)
    if not ok:
        print(f"[ERROR] Output validation failed: {err_msg}")
        return 1
    print("      Validation passed ✓")
    validated = True

    # ------------------------------------------------------------------
    # Phase 4 – postprocessing  (only the last run's frames are saved)
    # ------------------------------------------------------------------
    print(f"[4/4] Postprocessing — saving frames and MP4")

    with timer.measure("postprocessing"):
        raw_frames = last_output.frames[0]
        np_frames = frames_to_numpy(raw_frames)

        # Save individual PNG frames
        for idx, arr in enumerate(np_frames):
            frame_path = frames_dir / f"frame_{idx:04d}.png"
            Image.fromarray(arr).save(frame_path)

        # Save MP4
        mp4_path = output_dir / f"output_{args.precision}.mp4"
        imageio.mimwrite(
            str(mp4_path),
            np_frames,
            fps=5,
            codec="libx264",
        )

    print(f"      postprocessing: {timer.get('postprocessing'):.2f}s")
    print(f"      Frames saved → {frames_dir}/")
    print(f"      MP4 saved    → {mp4_path}")

    # ------------------------------------------------------------------
    # Total wall-clock  (sum of the four phases)
    # ------------------------------------------------------------------
    total = (
        timer.get("model_loading")
        + timer.get("preprocessing")
        + d_mean  # representative single-run cost
        + timer.get("postprocessing")
    )
    timer._measurements["total"] = total

    # ------------------------------------------------------------------
    # Write timing JSON
    # ------------------------------------------------------------------
    device_name = torch.cuda.get_device_name("cuda:0")

    timing_data = {
        "model_loading":   round(timer.get("model_loading"), 4),
        "preprocessing":   round(timer.get("preprocessing"), 4),
        "denoising_runs":  [round(t, 4) for t in denoising_times],
        "denoising_mean":  round(d_mean, 4),
        "denoising_stddev": round(d_std, 4),
        "postprocessing":  round(timer.get("postprocessing"), 4),
        "total":           round(total, 4),
        "peak_vram_gb":    round(peak_vram, 4),
        "precision":       args.precision,
        "num_frames":      args.num_frames,
        "num_steps":       args.num_steps,
        "num_runs":        args.num_runs,
        "device":          device_name,
        "validated":       validated,
    }

    json_path = output_dir / f"timing_{args.precision}.json"
    with open(json_path, "w") as fh:
        json.dump(timing_data, fh, indent=2)
    print(f"      Timing JSON  → {json_path}")

    # ------------------------------------------------------------------
    # Summary table
    # ------------------------------------------------------------------
    print_summary(timer, args.precision, args.num_runs, d_mean, d_std, peak_vram)

    return 0


if __name__ == "__main__":
    sys.exit(main())
