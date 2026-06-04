#!/usr/bin/env python3
"""Core inference script for Cosmos-Predict2.5-14B video generation.

Runs image-to-video inference through four timed phases:
  1. model_loading  — load the pipeline from HF Hub or local path
  2. preprocessing  — open and resize the input image
  3. denoising      — run N denoising passes, report mean ± stddev
  4. postprocessing — save frames as PNGs and an MP4

Outputs a JSON timing report and a human-readable summary table.
"""

import cosmos_rocm_patches  # noqa: F401

import argparse
import json
import os
import sys
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import torch
from PIL import Image


# ---------------------------------------------------------------------------
# Timer helper
# ---------------------------------------------------------------------------

class Timer:
    """Accumulates named timing measurements with CUDA-synchronised boundaries.

    Each named phase can be measured multiple times; all samples are stored
    in ``run_lists`` so that mean and stddev can be computed.  The
    ``measurements`` dict holds the *last* recorded value for convenience
    (single-shot phases like model_loading), while ``run_lists`` holds the
    full list of every recorded sample for that name.

    Usage::

        timer = Timer()
        with timer.measure("phase_name"):
            do_work()

        # For multi-run phases:
        for i in range(3):
            with timer.measure("denoising"):
                run_denoising()
        print(timer.run_lists["denoising"])        # [1.2, 1.1, 1.3]
        print(timer.mean("denoising"))             # 1.2
        print(timer.stddev("denoising"))           # 0.0816...
    """

    def __init__(self) -> None:
        self.measurements: Dict[str, float] = {}
        self.run_lists: Dict[str, List[float]] = {}

    @contextmanager
    def measure(self, name: str):
        """Context manager that records wall-clock seconds for *name*.

        Calls ``torch.cuda.synchronize()`` **before** reading
        ``time.perf_counter()`` on both entry and exit so that any
        outstanding GPU kernels are flushed and the measurement reflects
        true GPU time.
        """
        torch.cuda.synchronize()
        start = time.perf_counter()
        try:
            yield
        finally:
            torch.cuda.synchronize()
            end = time.perf_counter()
            elapsed = end - start
            self.measurements[name] = elapsed
            if name not in self.run_lists:
                self.run_lists[name] = []
            self.run_lists[name].append(elapsed)

    def mean(self, name: str) -> float:
        """Return the arithmetic mean of all samples for *name*."""
        samples = self.run_lists[name]
        return float(np.mean(samples))

    def stddev(self, name: str, ddof: int = 0) -> float:
        """Return the standard deviation of all samples for *name*."""
        samples = self.run_lists[name]
        return float(np.std(samples, ddof=ddof))


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description="Run Cosmos-Predict2.5-14B image-to-video inference.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--precision",
        choices=["bf16", "fp16"],
        default="bf16",
        help="Floating-point precision for the entire pipeline.",
    )
    parser.add_argument(
        "--model-path",
        type=str,
        default=None,
        help=(
            "Local path or HF Hub repo id.  "
            "Defaults to 'nvidia/Cosmos-Predict2.5-14B'."
        ),
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="outputs",
        help="Root directory for all outputs (frames, MP4, JSON).",
    )
    parser.add_argument(
        "--num-steps",
        type=int,
        default=35,
        help="Number of denoising inference steps.",
    )
    parser.add_argument(
        "--num-frames",
        type=int,
        default=24,
        help="Number of video frames to generate.",
    )
    parser.add_argument(
        "--num-runs",
        type=int,
        default=3,
        help="Number of denoising runs for mean ± stddev reporting.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Base random seed (run i uses seed + i).",
    )
    parser.add_argument(
        "--input-image",
        type=str,
        default="inputs/ball_on_table.png",
        help="Path to the conditioning input image.",
    )
    return parser.parse_args(argv)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _dtype_from_str(precision: str) -> torch.dtype:
    """Map CLI precision string to a torch dtype.

    The returned dtype is the **only** dtype used for the entire pipeline
    — never mix dtypes within a single run.
    """
    mapping = {
        "bf16": torch.bfloat16,
        "fp16": torch.float16,
    }
    return mapping[precision]


def _get_gpu_name() -> str:
    """Return the name of cuda:0, or 'unknown' if unavailable."""
    if torch.cuda.is_available():
        return torch.cuda.get_device_name(0)
    return "unknown"


def _peak_vram_gb() -> float:
    """Return peak allocated VRAM in GiB for cuda:0."""
    if torch.cuda.is_available():
        return torch.cuda.max_memory_allocated(0) / (1024 ** 3)
    return 0.0


def _print_summary_table(
    timings: Dict[str, float],
    denoising_runs: List[float],
    denoising_mean: float,
    denoising_stddev: float,
    peak_vram: float,
    precision: str,
    num_runs: int,
) -> None:
    """Print a human-readable summary table to stdout."""
    sep = "=" * 60
    print(f"\n{sep}")
    print(f"{'INFERENCE SUMMARY':^60}")
    print(sep)
    print(f"  {'Phase':<25} {'Time (s)':>12}")
    print(f"  {'-' * 25} {'-' * 12}")
    print(f"  {'model_loading':<25} {timings['model_loading']:>12.2f}")
    print(f"  {'preprocessing':<25} {timings['preprocessing']:>12.2f}")
    for i, dt in enumerate(denoising_runs):
        label = f"denoising run {i}"
        print(f"  {label:<25} {dt:>12.2f}")
    print(
        f"  {'denoising (mean±std)':<25} "
        f"{denoising_mean:>7.2f} ± {denoising_stddev:.2f}"
    )
    print(f"  {'postprocessing':<25} {timings['postprocessing']:>12.2f}")
    print(f"  {'-' * 25} {'-' * 12}")
    print(f"  {'total':<25} {timings['total']:>12.2f}")
    print()
    print(f"  {'Precision':<25} {precision:>12}")
    print(f"  {'Peak VRAM (GiB)':<25} {peak_vram:>12.2f}")
    print(f"  {'Device':<25} {_get_gpu_name():>12}")
    print(f"  {'Num runs':<25} {num_runs:>12}")
    print(sep)


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------

def _validate_output(output, num_frames: int) -> bool:
    """Validate the pipeline output before reporting results.

    Checks:
      - ``output.frames[0]`` has exactly *num_frames* frames.
      - Each frame is 1280×704 (W×H) with 3 colour channels.

    Returns ``True`` if valid, ``False`` otherwise.  Prints diagnostics on
    failure.
    """
    frames = output.frames[0]

    # --- frame count ---
    if len(frames) != num_frames:
        print(
            f"[VALIDATION ERROR] Expected {num_frames} frames, "
            f"got {len(frames)}.",
            file=sys.stderr,
        )
        return False

    # --- per-frame dimensions ---
    for idx, frame in enumerate(frames):
        if isinstance(frame, Image.Image):
            w, h = frame.size          # PIL: (width, height)
            channels = len(frame.getbands())
        else:
            # Assume numpy array (H, W, C)
            arr = np.asarray(frame)
            if arr.ndim == 3:
                h, w, channels = arr.shape
            elif arr.ndim == 2:
                h, w = arr.shape
                channels = 1
            else:
                print(
                    f"[VALIDATION ERROR] Frame {idx}: unexpected ndim "
                    f"{arr.ndim}.",
                    file=sys.stderr,
                )
                return False

        if w != 1280 or h != 704:
            print(
                f"[VALIDATION ERROR] Frame {idx}: expected 1280×704, "
                f"got {w}×{h}.",
                file=sys.stderr,
            )
            return False

        if channels != 3:
            print(
                f"[VALIDATION ERROR] Frame {idx}: expected 3 channels, "
                f"got {channels}.",
                file=sys.stderr,
            )
            return False

    return True


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main(argv: Optional[List[str]] = None) -> int:
    """Entry point.  Returns 0 on success, 1 on validation failure."""
    args = parse_args(argv)

    # Resolve model id -------------------------------------------------
    model_id: str = args.model_path or "nvidia/Cosmos-Predict2.5-14B"
    dtype = _dtype_from_str(args.precision)
    device = torch.device("cuda:0")

    timer = Timer()

    # ------------------------------------------------------------------
    # Phase 1 — model_loading
    # ------------------------------------------------------------------
    if args.precision == "fp16":
        print(
            "[WARNING] fp16 selected — some models may produce lower-quality "
            "results or NaN values with float16.  Prefer bf16 when possible."
        )

    print(f"Loading pipeline from '{model_id}' (dtype={dtype}) …")

    # Deferred import so that cosmos_rocm_patches is guaranteed to be
    # imported first (it lives at module top-level).
    from diffusers import Cosmos2_5_PredictBasePipeline  # noqa: E402

    with timer.measure("model_loading"):
        pipe = Cosmos2_5_PredictBasePipeline.from_pretrained(
            model_id,
            torch_dtype=dtype,
            attn_implementation="sdpa",
        )
        pipe = pipe.to(device)

    print(f"  model_loading: {timer.measurements['model_loading']:.2f}s")

    # ------------------------------------------------------------------
    # Phase 2 — preprocessing
    # ------------------------------------------------------------------
    print(f"Preprocessing input image '{args.input_image}' …")

    with timer.measure("preprocessing"):
        img = Image.open(args.input_image).convert("RGB")
        if img.size != (1280, 704):
            print(f"  Resizing image from {img.size} to (1280, 704) …")
            img = img.resize((1280, 704), Image.LANCZOS)

    print(f"  preprocessing: {timer.measurements['preprocessing']:.2f}s")

    # ------------------------------------------------------------------
    # Phase 3 — denoising (repeated num_runs times)
    # ------------------------------------------------------------------
    print(
        f"Running denoising ({args.num_runs} run(s), "
        f"{args.num_steps} steps, {args.num_frames} frames) …"
    )

    # Reset peak memory stats before the first run.
    torch.cuda.reset_peak_memory_stats(device)

    peak_vram_per_run: List[float] = []
    output = None  # will hold the last run's result

    for i in range(args.num_runs):
        generator = torch.Generator(device=device).manual_seed(
            args.seed + i
        )

        # timer.measure("denoising") calls torch.cuda.synchronize()
        # before BOTH time.perf_counter() reads (entry and exit).
        with timer.measure("denoising"):
            output = pipe(
                image=img,
                num_frames=args.num_frames,
                num_inference_steps=args.num_steps,
                generator=generator,
                height=704,
                width=1280,
            )

        run_peak = _peak_vram_gb()
        peak_vram_per_run.append(run_peak)

        elapsed = timer.run_lists["denoising"][-1]
        print(
            f"  run {i}: {elapsed:.2f}s  "
            f"(peak VRAM: {run_peak:.2f} GiB)"
        )

    # Retrieve per-run denoising times from the Timer's accumulated list.
    denoising_runs: List[float] = list(timer.run_lists["denoising"])
    denoising_mean = timer.mean("denoising")
    denoising_stddev = timer.stddev("denoising")

    print(
        f"Denoising: {denoising_mean:.2f} ± {denoising_stddev:.2f}s "
        f"(over {args.num_runs} runs)"
    )

    # --- Validation (mandatory before reporting) ----------------------
    assert output is not None, "No pipeline output captured."
    validated = _validate_output(output, args.num_frames)
    if not validated:
        print("[FATAL] Output validation failed.", file=sys.stderr)
        return 1

    print("  Validation passed ✓")

    peak_vram = max(peak_vram_per_run) if peak_vram_per_run else 0.0

    # ------------------------------------------------------------------
    # Phase 4 — postprocessing (only the LAST run's output is saved)
    # ------------------------------------------------------------------
    import imageio  # noqa: E402  (deferred to avoid import-time cost)

    frames_dir = Path(args.output_dir) / f"frames_{args.precision}"
    frames_dir.mkdir(parents=True, exist_ok=True)

    print(f"Saving outputs to '{args.output_dir}' …")

    with timer.measure("postprocessing"):
        frames = output.frames[0]

        # Save individual PNGs ----------------------------------------
        for idx, frame in enumerate(frames):
            if not isinstance(frame, Image.Image):
                frame = Image.fromarray(np.asarray(frame))
            frame.save(frames_dir / f"frame_{idx:04d}.png")

        # Save MP4 -----------------------------------------------------
        mp4_path = Path(args.output_dir) / f"output_{args.precision}.mp4"
        np_frames: List[np.ndarray] = []
        for frame in frames:
            if isinstance(frame, Image.Image):
                np_frames.append(np.asarray(frame))
            else:
                np_frames.append(np.asarray(frame))

        imageio.mimwrite(
            str(mp4_path),
            np_frames,
            fps=5,
            codec="libx264",
        )

    print(f"  postprocessing: {timer.measurements['postprocessing']:.2f}s")

    # ------------------------------------------------------------------
    # Compute total
    # ------------------------------------------------------------------
    total = (
        timer.measurements["model_loading"]
        + timer.measurements["preprocessing"]
        + sum(denoising_runs)
        + timer.measurements["postprocessing"]
    )
    timer.measurements["total"] = total

    # ------------------------------------------------------------------
    # Write timing JSON
    # ------------------------------------------------------------------
    timing_json_path = (
        Path(args.output_dir) / f"timing_{args.precision}.json"
    )
    timing_json_path.parent.mkdir(parents=True, exist_ok=True)

    timing_data = {
        "model_loading": timer.measurements["model_loading"],
        "preprocessing": timer.measurements["preprocessing"],
        "denoising_runs": denoising_runs,
        "denoising_mean": denoising_mean,
        "denoising_stddev": denoising_stddev,
        "postprocessing": timer.measurements["postprocessing"],
        "total": total,
        "peak_vram_gb": peak_vram,
        "precision": args.precision,
        "num_frames": args.num_frames,
        "num_steps": args.num_steps,
        "num_runs": args.num_runs,
        "device": _get_gpu_name(),
        "validated": validated,
    }

    with open(timing_json_path, "w") as f:
        json.dump(timing_data, f, indent=2)

    print(f"  Timing JSON written to '{timing_json_path}'")

    # ------------------------------------------------------------------
    # Summary table
    # ------------------------------------------------------------------
    _print_summary_table(
        timings=timer.measurements,
        denoising_runs=denoising_runs,
        denoising_mean=denoising_mean,
        denoising_stddev=denoising_stddev,
        peak_vram=peak_vram,
        precision=args.precision,
        num_runs=args.num_runs,
    )

    return 0


if __name__ == "__main__":
    sys.exit(main())
