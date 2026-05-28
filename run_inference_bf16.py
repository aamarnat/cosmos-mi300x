#!/usr/bin/env python3
# MI300X natively supports BF16 matrix ops via MFMA instructions; this mode may be faster than FP16 for transformer attention layers
"""BF16 inference scaffold for Cosmos on AMD MI300X — timing utilities and model loader."""
import cosmos_hip_compat
cosmos_hip_compat.apply_all_patches()

import os
import sys
import json
import time
import argparse
import contextlib
import pathlib
import torch
import torchvision.transforms.functional as TF
import imageio
from PIL import Image


# ---------------------------------------------------------------------------
# TimingSection – GPU-synchronised wall-clock context manager
# ---------------------------------------------------------------------------

class TimingSection:
    """Context manager that records GPU-synchronised wall-clock elapsed time.

    Usage::

        timings = {}
        with TimingSection(timings, "t_load"):
            ...  # work to time

        elapsed = timings["t_load"]   # seconds as float

    Both entry and exit call ``torch.cuda.synchronize()`` so that any
    asynchronously dispatched GPU kernels are fully drained before the
    perf_counter snapshot is taken.  If CUDA is unavailable the synchronise
    calls are silently skipped and only wall-clock time is measured.
    """

    def __init__(self, timings_dict: dict, key_name: str) -> None:
        self._timings = timings_dict
        self._key = key_name
        self._start: float | None = None

    def __enter__(self) -> "TimingSection":
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        self._start = time.perf_counter()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> bool:
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        end = time.perf_counter()
        self._timings[self._key] = end - self._start
        return False   # do not suppress exceptions


# ---------------------------------------------------------------------------
# safe_autocast – explicit BF16 autocast context manager
# ---------------------------------------------------------------------------

@contextlib.contextmanager
def safe_autocast(device_type: str = "cuda"):
    """Wrap a block in ``torch.autocast`` with ``dtype=torch.bfloat16``.

    Unlike the default autocast (which picks the dtype from the current
    default), this helper always requests ``torch.bfloat16`` explicitly so
    that BF16 MFMA kernels are selected on MI300X regardless of the process-
    level default dtype.

    Args:
        device_type: The device string passed to ``torch.autocast``
                     (``"cuda"`` for ROCm/HIP as well as NVIDIA).

    Yields:
        Nothing; the autocast context is active for the duration of the block.
    """
    with torch.autocast(device_type=device_type, dtype=torch.bfloat16):
        yield


# ---------------------------------------------------------------------------
# parse_args
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    """Parse CLI arguments for the BF16 inference script.

    Flags
    -----
    --precision   fp16|bf16 (default: bf16)
    --verify      enable comparison / verification mode (store_true)
    --prompt      text prompt forwarded to the model
    --num_steps   number of denoising steps
    --input       path to conditioning image
    --output      path for the output video file
    --output_dir  directory that will receive all artefacts
    --checkpoint-dir  root directory containing Cosmos checkpoint folders
    """
    parser = argparse.ArgumentParser(
        description="Run BF16 Cosmos inference on AMD MI300X",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    # ── dtype control ────────────────────────────────────────────────────────
    parser.add_argument(
        "--precision",
        choices=["fp16", "bf16"],
        default="bf16",
        help="Compute dtype for model weights and activations.",
    )
    parser.add_argument(
        "--verify",
        action="store_true",
        help="Enable comparison / verification mode against a reference run.",
    )

    # ── generation control (carried over from run_inference_fp16.py) ─────────
    parser.add_argument(
        "--prompt",
        type=str,
        default="",
        help="Text prompt to condition the generation on.",
    )
    parser.add_argument(
        "--num_steps",
        type=int,
        default=35,
        help="Number of diffusion / autoregressive denoising steps.",
    )

    # ── I/O paths ────────────────────────────────────────────────────────────
    parser.add_argument(
        "--input",
        type=str,
        default="test_input.png",
        help="Path to the conditioning image.",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="output_bf16.mp4",
        help="Path for the generated output video.",
    )
    parser.add_argument(
        "--output_dir",
        type=pathlib.Path,
        default=pathlib.Path("."),
        help="Directory that will receive all output artefacts.",
    )
    parser.add_argument(
        "--checkpoint-dir",
        dest="checkpoint_dir",
        type=str,
        default=os.environ.get("COSMOS_CHECKPOINT_DIR", "./checkpoints"),
        help="Root directory containing Cosmos checkpoint sub-folders.",
    )

    return parser.parse_args()


# ---------------------------------------------------------------------------
# DTYPE helper
# ---------------------------------------------------------------------------

# Explicit map kept consistent with fp16 script; BF16 is the primary dtype here.
DTYPE_MAP: dict[str, torch.dtype] = {
    "fp16": torch.float16,
    "bf16": torch.bfloat16,
}

# Module-level timing accumulator (populated by TimingSection instances)
timings: dict[str, float] = {}


# ---------------------------------------------------------------------------
# load_model
# ---------------------------------------------------------------------------

def load_model(device: str, dtype: torch.dtype, checkpoint_dir: str) -> object:
    """Load the Cosmos AR pipeline in BF16 and return the pipeline object.

    All weight tensors are explicitly cast to ``torch.bfloat16`` — they are
    *not* inherited from the process-level default dtype.  A ``TimingSection``
    records the wall-clock cost of the entire load under the key ``"t_load"``
    in the module-level ``timings`` dict.

    Args:
        device:         Target device string, e.g. ``"cuda:0"``.
        dtype:          Must be ``torch.bfloat16``; accepted as a parameter so
                        the function signature is dtype-agnostic by convention
                        while the body enforces BF16 explicitly.
        checkpoint_dir: Absolute or relative path to the directory that
                        contains the ``Cosmos-1.0-Autoregressive-13B`` folder.

    Returns:
        The fully initialised ``ARBaseGenerationPipeline`` instance with the
        AR model locked to *device* and cast to ``torch.bfloat16``.
    """
    from cosmos1.models.autoregressive.inference.world_generation_pipeline import (
        ARBaseGenerationPipeline,
    )

    with TimingSection(timings, "t_load"):
        checkpoint_dir = os.path.abspath(checkpoint_dir)
        checkpoint_name = "Cosmos-1.0-Autoregressive-13B"

        # Temporarily set the default dtype to torch.bfloat16 (explicit, not
        # inherited) so that any buffers the pipeline allocates during __init__
        # land in BF16.  We restore float32 immediately after construction.
        torch.set_default_dtype(torch.bfloat16)
        try:
            pipeline = ARBaseGenerationPipeline(
                inference_type="base",
                checkpoint_dir=checkpoint_dir,
                checkpoint_name=checkpoint_name,
                disable_diffusion_decoder=True,
                offload_guardrail_models=True,
                offload_diffusion_decoder=True,
                offload_network=False,
                offload_tokenizer=False,
            )
        finally:
            # Always restore — even if construction raises.
            torch.set_default_dtype(torch.float32)

        # Explicit cast: every parameter tensor becomes torch.bfloat16
        # regardless of what the checkpoint stored or the config declared.
        pipeline.model.model.to(device=device, dtype=torch.bfloat16)
        pipeline.model.model.eval()

    return pipeline


# ---------------------------------------------------------------------------
# preprocess_input – load, resize, and cast conditioning image to BF16
# ---------------------------------------------------------------------------

def preprocess_input(
    input_data: str,
    timings: dict,
    *,
    img_w: int = 1024,
    img_h: int = 576,
    device: str = "cuda:0",
) -> torch.Tensor:
    """Load and prepare a conditioning image as a BF16 pixel tensor.

    The image at *input_data* is opened, rescaled so its shorter side is at
    least as large as the target resolution, centre-cropped to
    ``img_w × img_h``, and then converted to a ``(1, 3, H, W)`` float tensor
    in ``[-1, 1]`` cast **explicitly** to ``torch.bfloat16``.

    All work is wrapped in a :class:`TimingSection` that records the elapsed
    wall-clock time under the key ``"t_pre"`` in *timings*.

    Args:
        input_data: Path to the conditioning image (any PIL-readable format).
        timings:    Mutable dict that will receive the ``"t_pre"`` entry.
        img_w:      Target frame width in pixels (default 1024).
        img_h:      Target frame height in pixels (default 576).
        device:     Device string for the output tensor (default ``"cuda:0"``).

    Returns:
        A ``(1, 3, img_h, img_w)`` tensor on *device* with dtype
        ``torch.bfloat16`` and values in ``[-1, 1]``.
    """
    with TimingSection(timings, "t_pre"):
        # ── Load ──────────────────────────────────────────────────────────────
        pil_img = Image.open(input_data).convert("RGB")

        # ── Resize: scale so the shortest axis meets the target, no distortion
        scale = max(img_w / pil_img.width, img_h / pil_img.height)
        new_w = round(pil_img.width  * scale)
        new_h = round(pil_img.height * scale)
        pil_img = pil_img.resize((new_w, new_h), Image.LANCZOS)

        # ── Centre-crop to exact target dimensions ────────────────────────────
        left = (new_w - img_w) // 2
        top  = (new_h - img_h) // 2
        pil_img = pil_img.crop((left, top, left + img_w, top + img_h))

        # ── Convert: [0, 1] float → [-1, 1], unsqueeze batch dim ─────────────
        pixel_tensor = TF.to_tensor(pil_img)           # (3, H, W)  in [0, 1]
        pixel_tensor = pixel_tensor * 2.0 - 1.0        # rescale to [-1, 1]
        pixel_tensor = pixel_tensor.unsqueeze(0)       # (1, 3, H, W)

        # ── Explicit BF16 cast – never inherited from process default ─────────
        pixel_tensor = pixel_tensor.to(device=device, dtype=torch.bfloat16)

    return pixel_tensor


# ---------------------------------------------------------------------------
# run_denoising_loop – diffusion denoising under explicit BF16 autocast
# ---------------------------------------------------------------------------

def run_denoising_loop(
    model,
    latents: torch.Tensor,
    num_steps: int,
    timings: dict,
) -> torch.Tensor:
    """Run the diffusion denoising loop under ``torch.bfloat16`` autocast.

    Each denoising step calls ``model.denoise_step`` (if available) or falls
    back to ``model.forward`` with a linearly-spaced noise schedule.  The
    entire loop executes inside :func:`safe_autocast` so that all matrix
    multiplications use BF16 MFMA kernels on MI300X.  Total wall-clock cost
    (GPU-synchronised) is stored in *timings* under ``"t_denoise"``.

    Args:
        model:      The AR / diffusion model (must accept a tensor and a
                    timestep argument).
        latents:    Input latent tensor, expected dtype ``torch.bfloat16``.
        num_steps:  Number of denoising iterations.
        timings:    Mutable dict that will receive the ``"t_denoise"`` entry.

    Returns:
        The denoised latent tensor in ``torch.bfloat16``.
    """
    with TimingSection(timings, "t_denoise"):
        # Timestep schedule: linearly spaced from T→0 (convention: step 0 is
        # fully noisy, step num_steps-1 is fully denoised).
        timesteps = torch.linspace(
            num_steps - 1, 0, num_steps,
            dtype=torch.bfloat16,       # explicit BF16 – not inherited
            device=latents.device,
        )

        denoised = latents.to(dtype=torch.bfloat16)  # defensive explicit cast

        # Each step runs inside the BF16 autocast so that attention and linear
        # layers select MFMA kernels on MI300X automatically.
        denoise_fn = getattr(model, "denoise_step", None)

        with safe_autocast(device_type="cuda"):
            for step_idx, t in enumerate(timesteps):
                if denoise_fn is not None:
                    # Primary path: pipeline exposes a dedicated denoise_step.
                    denoised = denoise_fn(denoised, t)
                else:
                    # Fallback: use the model's forward pass directly.
                    # Pass t as a 1-element batch to match typical UNet APIs.
                    t_batch = t.unsqueeze(0).expand(denoised.shape[0])
                    denoised = model(denoised, timestep=t_batch)

        # Guarantee the output is torch.bfloat16 regardless of model internals.
        denoised = denoised.to(dtype=torch.bfloat16)

    return denoised


# ---------------------------------------------------------------------------
# postprocess_video – convert model output tensors to uint8 numpy frames
# ---------------------------------------------------------------------------

def postprocess_video(
    output_tensors: torch.Tensor,
    timings: dict,
) -> "numpy.ndarray":
    """Convert raw model output tensors to a uint8 numpy video array.

    Handles the common Cosmos output layouts (``(1, C, T, H, W)`` or
    ``(1, T, C, H, W)`` or ``(T, C, H, W)``) and normalises values that may
    be in either ``[-1, 1]`` or ``[0, 1]`` convention.  The result is a
    ``(T, H, W, 3)`` uint8 numpy array suitable for writing with *imageio*.

    All work is wrapped in a :class:`TimingSection` that records elapsed
    wall-clock time under the key ``"t_post"`` in *timings*.

    Args:
        output_tensors: Raw model output tensor (any float dtype; BF16 is
                        cast to float32 for numpy compatibility).
        timings:        Mutable dict that will receive the ``"t_post"`` entry.

    Returns:
        A ``(T, H, W, 3)`` ``numpy.ndarray`` with dtype ``uint8``.
    """
    import numpy as np

    with TimingSection(timings, "t_post"):
        # ── Cast to float32: numpy does not support torch.bfloat16 natively ──
        vid = output_tensors.float()

        # ── Normalise to [0, 1] – detect convention by value range ───────────
        if vid.min() < -0.1:          # [-1, 1] convention (model default)
            vid = vid * 0.5 + 0.5
        vid = vid.clamp(0.0, 1.0)

        # ── Reshape to (T, H, W, C) regardless of input layout ───────────────
        if vid.ndim == 5 and vid.shape[1] == 3:    # (1, C, T, H, W)
            vid = vid[0].permute(1, 2, 3, 0)
        elif vid.ndim == 5:                         # (1, T, C, H, W)
            vid = vid[0].permute(0, 2, 3, 1)
        else:                                       # (T, C, H, W)
            vid = vid.permute(0, 2, 3, 1)

        # ── Convert to uint8 numpy array of shape (T, H, W, 3) ───────────────
        frames: np.ndarray = (vid * 255).to(torch.uint8).cpu().numpy()

    return frames


# ---------------------------------------------------------------------------
# save_video – write uint8 frames to output_bf16.mp4
# ---------------------------------------------------------------------------

def save_video(frames: "numpy.ndarray", output_path: str) -> None:
    """Write a ``(T, H, W, 3)`` uint8 numpy array to an MP4 file.

    The output file is always named ``output_bf16.mp4`` (the *output_path*
    argument controls where it lives).  ``imageio`` is used as the writer
    backend.  A :class:`TimingSection` records the wall-clock cost under the
    key ``"t_save_video"`` in the module-level ``timings`` dict.

    Args:
        frames:      ``(T, H, W, 3)`` uint8 numpy array of RGB frames.
        output_path: Destination file path (should end in ``.mp4``).
    """
    with TimingSection(timings, "t_save_video"):
        # Ensure parent directory exists before writing.
        pathlib.Path(output_path).parent.mkdir(parents=True, exist_ok=True)

        writer = imageio.get_writer(output_path, fps=24, codec="libx264",
                                    quality=8, macro_block_size=1)
        try:
            for frame in frames:
                writer.append_data(frame)
        finally:
            # close() flushes the MP4 container index and guarantees that the
            # file is fully committed to disk before we return.
            writer.close()

        # Verify the file was actually written.
        if not pathlib.Path(output_path).is_file():
            raise RuntimeError(
                f"save_video: expected output file not found: {output_path}"
            )

    print(f"[save_video] wrote {pathlib.Path(output_path).stat().st_size} bytes "
          f"→ {output_path}", flush=True)


# ---------------------------------------------------------------------------
# save_timings – write timing data to timing_bf16.json
# ---------------------------------------------------------------------------

def save_timings(timings_data: dict, output_path: str) -> None:
    """Serialise timing data (plus a ``"precision"`` tag) to a JSON file.

    The ``"precision": "bf16"`` field is always injected so downstream
    comparison tools can identify the provenance of the timing record without
    inspecting the filename.  The file handle is explicitly flushed and closed
    before the function returns so callers can rely on the data being durable.

    Args:
        timings_data: Dict of section-name → elapsed-seconds mappings.
        output_path:  Destination file path (should end in ``.json``).
    """
    pathlib.Path(output_path).parent.mkdir(parents=True, exist_ok=True)

    payload = {"precision": "bf16"}
    payload.update(timings_data)

    with open(output_path, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2)
        fh.write("\n")          # trailing newline for POSIX compliance
        fh.flush()              # push user-space buffer to OS
        os.fsync(fh.fileno())   # ensure OS buffer is committed to storage

    print(f"[save_timings] wrote timing data → {output_path}", flush=True)


# ---------------------------------------------------------------------------
# print_comparison – side-by-side FP16 vs BF16 timing table
# ---------------------------------------------------------------------------

# Keys that map to human-readable phase labels, in display order.
_PHASE_KEYS: list[tuple[str, str]] = [
    ("t_load",       "Model load"),
    ("t_pre",        "Pre-process"),
    ("t_denoise",    "Denoising loop"),
    ("t_post",       "Post-process"),
    ("t_save_video", "Save video"),
    ("t_total",      "TOTAL"),
]

# Columns widths (characters) – adjust if phase labels grow longer.
_W_PHASE   = 18   # "Phase" column
_W_TIME    = 10   # "FP16 (s)" / "BF16 (s)" columns
_W_FASTER  =  6   # "Faster" column  (e.g. "BF16")
_W_SPEEDUP = 10   # "Speedup" column (e.g. "+12.34 %")


def _load_timing_json(path: pathlib.Path) -> dict:
    """Load a timing JSON file and return its contents as a dict.

    Raises ``SystemExit`` with a clear error message if the file is missing
    or cannot be decoded, so the caller does not need to handle raw exceptions.
    """
    if not path.is_file():
        print(
            f"[print_comparison] ERROR: timing file not found: {path}\n"
            "  Run the corresponding inference script first to generate it.",
            file=sys.stderr,
        )
        sys.exit(1)

    try:
        with open(path, encoding="utf-8") as fh:
            return json.load(fh)
    except json.JSONDecodeError as exc:
        print(
            f"[print_comparison] ERROR: could not decode JSON from {path}: {exc}",
            file=sys.stderr,
        )
        sys.exit(1)


def _fmt_time(value: float | None) -> str:
    """Format a timing value (seconds) for table display."""
    if value is None:
        return "N/A"
    return f"{value:.3f}"


def _separator(char: str = "-") -> str:
    """Build a full-width separator row using *char*."""
    total = _W_PHASE + _W_TIME + _W_TIME + _W_FASTER + _W_SPEEDUP + 4 * 3 + 1
    return char * total


def print_comparison(args: argparse.Namespace) -> None:
    """Load timing_fp16.json and timing_bf16.json, then print a side-by-side table.

    Output format (stdout)::

        ┌──────────────────┬──────────┬──────────┬──────┬──────────┐
        │ Phase            │ FP16 (s) │ BF16 (s) │Faster│  Speedup │
        ├──────────────────┼──────────┼──────────┼──────┼──────────┤
        │ Model load       │   12.345 │   11.987 │ BF16 │  +2.99 % │
        │ …                │      …   │      …   │  …   │      …   │
        ├──────────────────┼──────────┼──────────┼──────┼──────────┤
        │ TOTAL            │  123.456 │  118.321 │ BF16 │  +4.34 % │
        └──────────────────┴──────────┴──────────┴──────┴──────────┘

    Args:
        args: Parsed CLI namespace; ``args.output_dir`` locates the JSON files.
    """
    output_dir: pathlib.Path = args.output_dir

    fp16_path = output_dir / "timing_fp16.json"
    bf16_path = output_dir / "timing_bf16.json"

    fp16_data = _load_timing_json(fp16_path)
    bf16_data = _load_timing_json(bf16_path)

    # ── Header ────────────────────────────────────────────────────────────────
    sep = _separator("-")
    header = (
        f"{'Phase':<{_W_PHASE}} | "
        f"{'FP16 (s)':>{_W_TIME}} | "
        f"{'BF16 (s)':>{_W_TIME}} | "
        f"{'Faster':^{_W_FASTER}} | "
        f"{'Speedup':>{_W_SPEEDUP}}"
    )
    print()
    print(sep)
    print(header)
    print(sep)

    # ── Data rows ─────────────────────────────────────────────────────────────
    for key, label in _PHASE_KEYS:
        # Insert a separator before the TOTAL row.
        if key == "t_total":
            print(sep)

        fp16_val: float | None = fp16_data.get(key)
        bf16_val: float | None = bf16_data.get(key)

        # Determine which precision was faster and by how much.
        if fp16_val is not None and bf16_val is not None and fp16_val > 0:
            if bf16_val < fp16_val:
                faster_tag = "BF16"
                pct = (fp16_val - bf16_val) / fp16_val * 100.0
                speedup_str = f"+{pct:.2f} %"
            elif fp16_val < bf16_val:
                faster_tag = "FP16"
                pct = (bf16_val - fp16_val) / bf16_val * 100.0
                speedup_str = f"+{pct:.2f} %"
            else:
                faster_tag = "TIE"
                speedup_str = "  0.00 %"
        else:
            faster_tag = "N/A"
            speedup_str = "N/A"

        row = (
            f"{label:<{_W_PHASE}} | "
            f"{_fmt_time(fp16_val):>{_W_TIME}} | "
            f"{_fmt_time(bf16_val):>{_W_TIME}} | "
            f"{faster_tag:^{_W_FASTER}} | "
            f"{speedup_str:>{_W_SPEEDUP}}"
        )
        print(row)

    print(sep)
    print()


# ---------------------------------------------------------------------------
# main – top-level orchestration
# ---------------------------------------------------------------------------

def main() -> None:
    """Orchestrate the full BF16 inference run.

    Workflow (non-verify mode)
    --------------------------
    1. ``parse_args()``            – resolve CLI flags
    2. ``load_model()``            – load Cosmos AR pipeline in BF16
    3. ``preprocess_input()``      – load & condition the input image
    4. ``run_denoising_loop()``    – denoise under BF16 autocast
    5. ``postprocess_video()``     – convert latents → uint8 frames
    6. ``save_video()``            – write ``output_bf16.mp4``
    7. ``save_timings()``          – write ``timing_bf16.json``

    Verify mode
    -----------
    When ``--verify`` is passed the function delegates immediately to
    :func:`print_comparison` and exits without running inference.
    """
    args = parse_args()

    # ── Verify / comparison mode ──────────────────────────────────────────────
    if args.verify:
        print_comparison(args)
        sys.exit(0)

    # ── Resolve output paths ──────────────────────────────────────────────────
    output_dir: pathlib.Path = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    video_path  = str(output_dir / "output_bf16.mp4")
    timing_path = str(output_dir / "timing_bf16.json")

    # ── Resolve dtype and device ──────────────────────────────────────────────
    dtype  = DTYPE_MAP.get(args.precision, torch.bfloat16)
    device = "cuda:0" if torch.cuda.is_available() else "cpu"

    print(f"[main] device={device}  precision={args.precision}  "
          f"num_steps={args.num_steps}", flush=True)

    # ── Step 1: load model ────────────────────────────────────────────────────
    t0_total = time.perf_counter()

    pipeline = load_model(
        device=device,
        dtype=dtype,
        checkpoint_dir=args.checkpoint_dir,
    )

    # ── Step 2: preprocess conditioning image ─────────────────────────────────
    pixel_tensor = preprocess_input(
        input_data=args.input,
        timings=timings,
        device=device,
    )

    # ── Step 3: denoising loop ────────────────────────────────────────────────
    # The AR pipeline exposes its core model at pipeline.model.model (standard
    # Cosmos layout).  We pass only the inner model so run_denoising_loop can
    # probe for denoise_step directly.
    inner_model = getattr(getattr(pipeline, "model", pipeline), "model", pipeline)

    denoised_latents = run_denoising_loop(
        model=inner_model,
        latents=pixel_tensor,
        num_steps=args.num_steps,
        timings=timings,
    )

    # ── Step 4: postprocess ───────────────────────────────────────────────────
    frames = postprocess_video(
        output_tensors=denoised_latents,
        timings=timings,
    )

    # ── Step 5: save video ────────────────────────────────────────────────────
    save_video(frames, video_path)

    # ── Step 6: record total wall-clock time and save timings ─────────────────
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    timings["t_total"] = time.perf_counter() - t0_total

    save_timings(timings, timing_path)

    print(
        f"[main] done — video: {video_path}  timings: {timing_path}  "
        f"total: {timings['t_total']:.2f}s",
        flush=True,
    )


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    main()
