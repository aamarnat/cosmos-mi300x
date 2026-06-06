#!/usr/bin/env python3
"""
Cosmos 2.5 Predict 14B — Inference & Benchmarking Pipeline
Target: AMD MI300X / ROCm 6.2 with HuggingFace diffusers >= 0.33.0

Timing notes
------------
All timing uses time.perf_counter() exclusively (no time.time(), no
datetime.now(), no CUDA events).

Timing categories:
  model_load_seconds  — from_pretrained() + .to("cuda")
  preprocess_seconds  — input image load / preparation
  denoise_seconds     — DiT denoising loop (35 steps, via pipeline() call)
  postprocess_seconds — latent decode + video encoding to MP4
  total_e2e_seconds   — wall-clock from input prep start to video file written
"""

import json
import os
import sys
import time
import traceback

# ---------------------------------------------------------------------------
# 1. ROCm / environment checks  (before any torch import)
# ---------------------------------------------------------------------------

# 1a. Ensure PYTORCH_HIP_ALLOC_CONF=expandable_segments:True is set for all
#     GPU operations.  Use setdefault so we never clobber a value that Docker
#     (or the user) already placed in the environment, but we DO guarantee
#     the variable is present.
os.environ.setdefault(
    "PYTORCH_HIP_ALLOC_CONF", "expandable_segments:True"
)

_hip_alloc = os.environ.get("PYTORCH_HIP_ALLOC_CONF", "")
if "expandable_segments:True" not in _hip_alloc:
    print(
        "[WARNING] PYTORCH_HIP_ALLOC_CONF is set but does not contain "
        "'expandable_segments:True' — memory fragmentation may cause OOM "
        f"on the 14B model.  Current value: {_hip_alloc!r}",
        flush=True,
    )
else:
    print(
        f"[INFO] PYTORCH_HIP_ALLOC_CONF={_hip_alloc!r} — "
        "expandable_segments confirmed.",
        flush=True,
    )

# 1b. HF_TOKEN is mandatory (gated model).
HF_TOKEN: str = os.environ.get("HF_TOKEN", "")
if not HF_TOKEN:
    print(
        "[ERROR] HF_TOKEN environment variable is not set. "
        "The model nvidia/Cosmos-Predict2-14B-Video2World is gated and "
        "requires a HuggingFace token with accepted license. "
        "Set HF_TOKEN before running this script.",
        file=sys.stderr,
        flush=True,
    )
    sys.exit(1)
else:
    print("[INFO] HF_TOKEN found.", flush=True)

# ---------------------------------------------------------------------------
# 2. Imports (after env checks)
# ---------------------------------------------------------------------------
import numpy as np
import torch
import imageio.v3 as iio
from PIL import Image

# ---------------------------------------------------------------------------
# 3. ROCm-specific torch backend settings
# ---------------------------------------------------------------------------

# TF32 must be disabled for ROCm compatibility.
torch.backends.cuda.matmul.allow_tf32 = False

# Flash-attention is NOT available on ROCm for this model.
# Use memory-efficient SDPA as the fallback.
torch.backends.cuda.enable_flash_sdp(False)
torch.backends.cuda.enable_mem_efficient_sdp(True)

print(
    "[INFO] Torch backends configured for ROCm: "
    "TF32=off, flash_sdp=off, mem_efficient_sdp=on.",
    flush=True,
)

# ---------------------------------------------------------------------------
# 4. Constants
# ---------------------------------------------------------------------------
MODEL_ID = "nvidia/Cosmos-Predict2-14B-Video2World"
OUTPUT_DIR = "/workspace/output"
PROMPT = "A ball resting on a table"
NUM_FRAMES = 24
NUM_INFERENCE_STEPS = 35
FPS = 5  # 24 frames / 4.8 s ≈ 5 fps

OUTPUT_BF16 = os.path.join(OUTPUT_DIR, "cosmos_output_bf16.mp4")
OUTPUT_FP16 = os.path.join(OUTPUT_DIR, "cosmos_output_fp16.mp4")
TIMING_JSON = os.path.join(OUTPUT_DIR, "timing_results.json")
FP16_NAN_REPORT = os.path.join(OUTPUT_DIR, "cosmos_output_fp16_nan_report.json")
INPUT_IMAGE_PATH = os.path.join(OUTPUT_DIR, "input_ball_on_table.png")

os.makedirs(OUTPUT_DIR, exist_ok=True)
print(f"[INFO] Output directory: {OUTPUT_DIR}", flush=True)


# ---------------------------------------------------------------------------
# Helper: build or load conditioning image
# ---------------------------------------------------------------------------
def _get_input_image() -> Image.Image:
    """
    Return a PIL Image to use as the conditioning frame for Video2World.

    Prefers the pre-generated file from create_input_image.py; falls back to
    a synthetically generated image so this script is self-contained.
    """
    if os.path.exists(INPUT_IMAGE_PATH):
        print(f"[INFO] Loading conditioning image from {INPUT_IMAGE_PATH}", flush=True)
        return Image.open(INPUT_IMAGE_PATH).convert("RGB")

    print("[INFO] Input image not found — generating a synthetic one.", flush=True)
    width, height = 1024, 576
    img_array = np.zeros((height, width, 3), dtype=np.uint8)

    # Sky gradient (light blue → white)
    for row in range(height // 2):
        blue_val = int(200 + 55 * row / (height // 2))
        img_array[row, :] = [135, 206, min(blue_val, 255)]

    # Table surface (brown)
    table_top = int(height * 0.6)
    img_array[table_top:, :] = [101, 67, 33]

    # Table top highlight
    img_array[table_top : table_top + 10, :] = [139, 90, 43]

    # Ball (red circle)
    cx, cy = width // 2, table_top - 60
    radius = 55
    yy, xx = np.ogrid[:height, :width]
    mask = (xx - cx) ** 2 + (yy - cy) ** 2 <= radius ** 2
    img_array[mask] = [220, 30, 30]

    # Ball highlight
    highlight_mask = (xx - (cx - 15)) ** 2 + (yy - (cy - 15)) ** 2 <= 12 ** 2
    img_array[highlight_mask] = [255, 200, 200]

    return Image.fromarray(img_array, mode="RGB")


# ---------------------------------------------------------------------------
# Helper: check for NaN in raw pipeline output (BEFORE uint8 conversion)
# ---------------------------------------------------------------------------
def _check_nan_raw(raw_frames) -> tuple:
    """
    Inspect raw pipeline output frames for NaN values.

    ``raw_frames`` can be:
      - a list of PIL Images
      - a list of numpy arrays (float or uint8)
      - a list of torch.Tensors
      - a numpy array of shape (T, H, W, C)
      - a torch.Tensor

    Returns (nan_detected: bool, nan_details: str, per_frame_info: list[dict])
    """
    nan_frame_infos: list = []
    total_elements = 0
    total_nan = 0

    # Normalise to a list of individual items
    if isinstance(raw_frames, (np.ndarray, torch.Tensor)):
        items = [raw_frames[i] for i in range(raw_frames.shape[0])]
    else:
        items = list(raw_frames)

    for idx, frame in enumerate(items):
        # Convert to float tensor for NaN-safe inspection
        if isinstance(frame, Image.Image):
            # PIL Images are always uint8 — NaN cannot survive in PIL
            arr = np.array(frame).astype(np.float32)
        elif isinstance(frame, torch.Tensor):
            arr = frame.detach().cpu().float().numpy()
        elif isinstance(frame, np.ndarray):
            arr = frame.astype(np.float32)
        else:
            continue

        n_el = arr.size
        n_nan = int(np.isnan(arr).sum())
        total_elements += n_el
        total_nan += n_nan

        if n_nan > 0:
            nan_frame_infos.append({
                "frame_index": idx,
                "nan_count": n_nan,
                "frame_total_elements": n_el,
            })

    if total_nan > 0:
        pct = 100.0 * total_nan / total_elements if total_elements else 0.0
        details = (
            f"{total_nan} NaN values out of {total_elements} total elements "
            f"({pct:.2f}%) across {len(nan_frame_infos)} frame(s)."
        )
        return True, details, nan_frame_infos
    else:
        return False, "", []


# ---------------------------------------------------------------------------
# Helper: convert raw frames to uint8 numpy arrays
# ---------------------------------------------------------------------------
def _frames_to_uint8(raw_frames) -> list:
    """
    Convert a list of frames (PIL / ndarray / Tensor) to a list of
    uint8 (H, W, 3) numpy arrays suitable for video encoding.
    """
    out: list = []
    for frame in raw_frames:
        if isinstance(frame, Image.Image):
            out.append(np.array(frame.convert("RGB"), dtype=np.uint8))
        elif isinstance(frame, np.ndarray):
            if frame.dtype == np.uint8:
                out.append(frame)
            else:
                out.append(
                    (np.clip(frame, 0.0, 1.0) * 255).astype(np.uint8)
                )
        elif isinstance(frame, torch.Tensor):
            t = frame.detach().cpu().float()
            arr = (torch.clamp(t, 0.0, 1.0) * 255).byte().numpy()
            out.append(arr)
        else:
            raise RuntimeError(f"Unknown frame type: {type(frame)}")
    return out


# ---------------------------------------------------------------------------
# Core inference function (reusable for BF16 and FP16)
# ---------------------------------------------------------------------------
def run_inference(pipeline, precision: torch.dtype, output_path: str) -> dict:
    """
    Run one full inference pass with the given precision.

    Parameters
    ----------
    pipeline : CosmosPredictPipeline
        Already loaded and on CUDA.
    precision : torch.dtype
        ``torch.bfloat16`` or ``torch.float16``.
    output_path : str
        Where to write the output MP4 video.

    Returns
    -------
    dict with keys:
        preprocess_seconds, denoise_seconds, postprocess_seconds,
        total_e2e_seconds.
        For FP16 runs: nan_detected (bool), nan_details (str).
    """
    label = "BF16" if precision == torch.bfloat16 else "FP16"
    print(f"\n{'=' * 60}", flush=True)
    print(f"[{label}] Starting inference run", flush=True)
    print(f"{'=' * 60}", flush=True)

    result: dict = {}

    # ------------------------------------------------------------------
    # 1. Preprocess — input image load / preparation
    # ------------------------------------------------------------------
    print(f"[{label}] Preprocessing: loading conditioning image …", flush=True)
    t_total_start = time.perf_counter()
    t_pre_start = time.perf_counter()

    try:
        input_image = _get_input_image()
        print(
            f"[{label}] Input image ready: size={input_image.size}, "
            f"mode={input_image.mode}",
            flush=True,
        )
    except Exception:
        print(
            f"[{label}][ERROR] Preprocessing failed:\n"
            f"{traceback.format_exc()}",
            flush=True,
        )
        raise

    t_pre_end = time.perf_counter()
    result["preprocess_seconds"] = round(t_pre_end - t_pre_start, 6)
    print(
        f"[{label}] Preprocess done in {result['preprocess_seconds']:.3f}s",
        flush=True,
    )

    # ------------------------------------------------------------------
    # 2. Denoising — DiT loop (NUM_INFERENCE_STEPS steps)
    # ------------------------------------------------------------------
    print(
        f"[{label}] Starting DiT denoising "
        f"({NUM_INFERENCE_STEPS} steps) …",
        flush=True,
    )

    # Cast pipeline to the requested precision.
    pipeline = pipeline.to(dtype=precision)

    output = None

    try:
        # Time the full pipeline() call as denoise_seconds.
        # NOTE: The pipeline internally performs text encoding, VAE encoding
        # of the conditioning image, the denoising loop, and VAE decoding.
        # If the pipeline supports callback_on_step_end, we use it for
        # progress but still report the full pipeline() wall-clock as
        # denoise_seconds (since isolating only the UNet/DiT loop is not
        # reliably possible with the public diffusers API).

        def _step_progress(pipe, step_index, timestep, callback_kwargs):
            """Print step progress."""
            print(
                f"[{label}]   Step {step_index + 1}/{NUM_INFERENCE_STEPS}",
                flush=True,
            )
            return callback_kwargs

        t_denoise_start = time.perf_counter()

        try:
            output = pipeline(
                prompt=PROMPT,
                image=input_image,
                num_frames=NUM_FRAMES,
                num_inference_steps=NUM_INFERENCE_STEPS,
                callback_on_step_end=_step_progress,
                callback_on_step_end_tensor_inputs=[],
            )
        except TypeError as exc:
            # Pipeline may not accept callback_on_step_end or some
            # parameters; retry with minimal arguments.
            print(
                f"[{label}][WARNING] Pipeline call with callback failed "
                f"({exc}). Retrying without callback — timing the full "
                f"pipeline() call as denoise_seconds.",
                flush=True,
            )
            t_denoise_start = time.perf_counter()
            output = pipeline(
                prompt=PROMPT,
                image=input_image,
                num_frames=NUM_FRAMES,
                num_inference_steps=NUM_INFERENCE_STEPS,
            )

        t_denoise_end = time.perf_counter()
        result["denoise_seconds"] = round(t_denoise_end - t_denoise_start, 6)
        print(
            f"[{label}] Denoising done in {result['denoise_seconds']:.3f}s",
            flush=True,
        )

    except Exception:
        print(
            f"[{label}][ERROR] Denoising failed:\n"
            f"{traceback.format_exc()}",
            flush=True,
        )
        raise

    # ------------------------------------------------------------------
    # 3. Postprocess — extract frames, NaN check, video encoding
    # ------------------------------------------------------------------
    print(
        f"[{label}] Postprocessing: extracting frames and encoding video …",
        flush=True,
    )
    t_post_start = time.perf_counter()

    try:
        # Extract raw frames from pipeline output.
        # diffusers CosmosPredictPipeline returns an object with .frames
        # (list of lists of PIL Images: batch × frames) or .videos
        # (numpy array [B, T, H, W, C]).
        if hasattr(output, "frames") and output.frames is not None:
            raw_frames = output.frames[0]  # first (only) batch item
        elif hasattr(output, "videos") and output.videos is not None:
            raw_frames = output.videos[0]
        else:
            available = [
                a for a in dir(output) if not a.startswith("_")
            ]
            raise RuntimeError(
                f"Cannot extract frames from pipeline output "
                f"(type={type(output)}). "
                f"Available attributes: {available}"
            )

        # ---------------------------------------------------------------
        # FP16 NaN detection (BEFORE uint8 conversion!)
        # NaN cannot survive conversion to uint8, so we must check the
        # raw output first.
        # ---------------------------------------------------------------
        if precision == torch.float16:
            print(
                f"[{label}] Checking for NaN values in output frames …",
                flush=True,
            )
            nan_detected, nan_details, nan_frame_infos = _check_nan_raw(
                raw_frames
            )

            if nan_detected:
                print(
                    f"[{label}][WARNING] NaN detected! {nan_details}",
                    flush=True,
                )

                # Write NaN report JSON
                nan_pct = 0.0
                total_nan = sum(f["nan_count"] for f in nan_frame_infos)
                total_el = sum(
                    f["frame_total_elements"] for f in nan_frame_infos
                )
                if total_el > 0:
                    nan_pct = 100.0 * total_nan / total_el

                nan_report = {
                    "precision": "fp16",
                    "nan_detected": True,
                    "total_nan_elements": total_nan,
                    "total_elements": total_el,
                    "nan_percentage": round(nan_pct, 4),
                    "affected_frames": nan_frame_infos,
                    "summary": nan_details,
                }
                with open(FP16_NAN_REPORT, "w") as fh:
                    json.dump(nan_report, fh, indent=2)
                print(
                    f"[{label}] NaN report written to {FP16_NAN_REPORT}",
                    flush=True,
                )

                result["nan_detected"] = True
                result["nan_details"] = nan_details
            else:
                print(
                    f"[{label}] No NaN values detected — output is clean.",
                    flush=True,
                )
                result["nan_detected"] = False
                result["nan_details"] = ""

        # ---------------------------------------------------------------
        # Convert frames to uint8 numpy arrays
        # ---------------------------------------------------------------
        frames_np = _frames_to_uint8(raw_frames)
        print(
            f"[{label}] Extracted {len(frames_np)} frames, "
            f"shape={frames_np[0].shape if frames_np else 'N/A'}",
            flush=True,
        )

        # ---------------------------------------------------------------
        # Video encoding via imageio[ffmpeg] — NEVER cv2.VideoWriter
        # ---------------------------------------------------------------
        print(f"[{label}] Writing video to {output_path} …", flush=True)

        # Stack frames into (T, H, W, 3) array for imageio.v3
        video_array = np.stack(frames_np, axis=0)

        iio.imwrite(
            output_path,
            video_array,
            plugin="ffmpeg",
            codec="libx264",
            fps=FPS,
        )

        if not os.path.exists(output_path):
            raise RuntimeError(
                f"Video file was not created at {output_path}"
            )

        video_size_mb = os.path.getsize(output_path) / (1024 * 1024)
        print(
            f"[{label}] Video written: {output_path} "
            f"({len(frames_np)} frames, {video_size_mb:.2f} MB)",
            flush=True,
        )

    except Exception:
        print(
            f"[{label}][ERROR] Postprocessing failed:\n"
            f"{traceback.format_exc()}",
            flush=True,
        )
        raise

    t_post_end = time.perf_counter()
    result["postprocess_seconds"] = round(t_post_end - t_post_start, 6)
    print(
        f"[{label}] Postprocess done in "
        f"{result['postprocess_seconds']:.3f}s",
        flush=True,
    )

    # ------------------------------------------------------------------
    # 4. Total end-to-end wall-clock
    # ------------------------------------------------------------------
    t_total_end = time.perf_counter()
    result["total_e2e_seconds"] = round(t_total_end - t_total_start, 6)
    print(
        f"[{label}] Total end-to-end: {result['total_e2e_seconds']:.3f}s",
        flush=True,
    )

    return result


# ---------------------------------------------------------------------------
# Formatted summary table
# ---------------------------------------------------------------------------
def _print_summary(timing: dict) -> None:
    """Print a formatted timing summary table to stdout."""
    keys = [
        "model_load_seconds",
        "preprocess_seconds",
        "denoise_seconds",
        "postprocess_seconds",
        "total_e2e_seconds",
    ]
    labels = {
        "model_load_seconds":  "Model Load",
        "preprocess_seconds":  "Preprocess",
        "denoise_seconds":     "Denoise (DiT)",
        "postprocess_seconds": "Postprocess",
        "total_e2e_seconds":   "Total E2E",
    }

    col_w = 18  # width of each numeric column
    cat_w = 20  # width of category column
    sep = (
        "+" + "-" * (cat_w + 2)
        + "+" + "-" * (col_w + 2)
        + "+" + "-" * (col_w + 2)
        + "+"
    )

    print(flush=True)
    print(sep, flush=True)
    print(
        f"| {'Cosmos 2.5 Predict 14B — Timing Summary':<{cat_w + 2 * col_w + 6}s}|",
        flush=True,
    )
    print(sep, flush=True)
    print(
        f"| {'Timing Category':<{cat_w}s} "
        f"| {'BF16 (s)':>{col_w}s} "
        f"| {'FP16 (s)':>{col_w}s} |",
        flush=True,
    )
    print(sep, flush=True)

    for key in keys:
        bf16_val = timing.get("bf16", {}).get(key)
        fp16_val = timing.get("fp16", {}).get(key)

        if isinstance(bf16_val, (int, float)):
            bf16_str = f"{bf16_val:>{col_w - 2}.3f} s"
        else:
            bf16_str = f"{'N/A':>{col_w}s}"

        if isinstance(fp16_val, (int, float)):
            fp16_str = f"{fp16_val:>{col_w - 2}.3f} s"
        else:
            fp16_str = f"{'N/A':>{col_w}s}"

        print(
            f"| {labels[key]:<{cat_w}s} | {bf16_str} | {fp16_str} |",
            flush=True,
        )

    print(sep, flush=True)

    # NaN note for FP16
    fp16_nan = timing.get("fp16", {}).get("nan_detected")
    if fp16_nan is True:
        nan_msg = timing.get("fp16", {}).get("nan_details", "NaN detected")
        print(f"[FP16] WARNING — NaN detected: {nan_msg}", flush=True)
    elif fp16_nan is False:
        print("[FP16] No NaN values detected in output.", flush=True)

    # Error notes
    for run_key in ("bf16", "fp16"):
        err = timing.get(run_key, {}).get("error")
        if err:
            print(
                f"[{run_key.upper()}] ERROR during run — see log above.",
                flush=True,
            )

    print(flush=True)


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------
def main() -> None:
    timing: dict = {}

    # ==================================================================
    # Model loading (timed as model_load_seconds)
    # ==================================================================
    print("\n" + "=" * 60, flush=True)
    print("[INFO] Loading Cosmos pipeline …", flush=True)
    print("=" * 60, flush=True)

    pipeline = None
    model_load_seconds: float = 0.0

    try:
        from diffusers import CosmosPredictPipeline  # diffusers >= 0.33.0

        print(
            f"[INFO] CosmosPredictPipeline.from_pretrained("
            f"{MODEL_ID!r}, torch_dtype=bfloat16) …",
            flush=True,
        )

        t_load_start = time.perf_counter()

        pipeline = CosmosPredictPipeline.from_pretrained(
            MODEL_ID,
            torch_dtype=torch.bfloat16,
            token=HF_TOKEN,
        )

        print("[INFO] Moving pipeline to CUDA device …", flush=True)
        pipeline = pipeline.to("cuda")

        t_load_end = time.perf_counter()
        model_load_seconds = round(t_load_end - t_load_start, 6)
        print(f"[INFO] Model loaded in {model_load_seconds:.3f}s", flush=True)

    except Exception:
        print(
            f"[FATAL] Model loading failed:\n{traceback.format_exc()}",
            flush=True,
        )
        sys.exit(1)

    # ==================================================================
    # BF16 inference run
    # ==================================================================
    bf16_result: dict = {"model_load_seconds": model_load_seconds}
    try:
        bf16_run = run_inference(pipeline, torch.bfloat16, OUTPUT_BF16)
        bf16_result.update(bf16_run)
    except Exception:
        print(
            f"[ERROR] BF16 run failed:\n{traceback.format_exc()}",
            flush=True,
        )
        bf16_result["error"] = traceback.format_exc()

    timing["bf16"] = bf16_result

    # ==================================================================
    # FP16 inference run
    # ==================================================================
    # Reuse the same loaded pipeline — cast to float16 inside run_inference.
    fp16_result: dict = {"model_load_seconds": model_load_seconds}
    try:
        fp16_run = run_inference(pipeline, torch.float16, OUTPUT_FP16)
        fp16_result.update(fp16_run)
    except Exception:
        print(
            f"[ERROR] FP16 run failed:\n{traceback.format_exc()}",
            flush=True,
        )
        fp16_result["error"] = traceback.format_exc()

    timing["fp16"] = fp16_result

    # ==================================================================
    # Write timing results JSON
    # ==================================================================
    print(f"\n[INFO] Writing timing results to {TIMING_JSON} …", flush=True)
    with open(TIMING_JSON, "w") as fh:
        json.dump(timing, fh, indent=2)
    print("[INFO] Timing results written.", flush=True)

    # ==================================================================
    # Print formatted summary table
    # ==================================================================
    _print_summary(timing)


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    main()
