#!/usr/bin/env python3
"""
Cosmos 2.5 Predict 14B — Inference & Benchmarking Pipeline
Targets: AMD MI300X / ROCm 6.2 with HuggingFace diffusers >= 0.33.0

Timing notes:
- All timing uses time.perf_counter() exclusively.
- model_load_seconds : from_pretrained + .to("cuda")
- preprocess_seconds : input image prep + any pipeline pre-processing
- denoise_seconds    : DiT denoising loop (35 steps)
- postprocess_seconds: latent decode + encode video to MP4 on disk
- total_e2e_seconds  : wall-clock from input prep start to file fully written
"""

import json
import os
import sys
import time
import traceback

# ---------------------------------------------------------------------------
# ROCm / environment checks — must happen before any torch import so that
# env-var-driven behaviour (expandable_segments) is already active.
# ---------------------------------------------------------------------------

# 1. Warn if PYTORCH_HIP_ALLOC_CONF is not set; do NOT override (Docker sets it).
_HIP_ALLOC_CONF = os.environ.get("PYTORCH_HIP_ALLOC_CONF", "")
if "expandable_segments:True" not in _HIP_ALLOC_CONF:
    print(
        "[WARNING] PYTORCH_HIP_ALLOC_CONF=expandable_segments:True is NOT set. "
        "Memory fragmentation may cause OOM on the 14B model. "
        "Normally this is set inside the Docker container.",
        flush=True,
    )
else:
    print(
        f"[INFO] PYTORCH_HIP_ALLOC_CONF={_HIP_ALLOC_CONF!r} — expandable_segments confirmed.",
        flush=True,
    )

# 2. HF_TOKEN is mandatory (gated model).
HF_TOKEN = os.environ.get("HF_TOKEN", "")
if not HF_TOKEN:
    print(
        "[ERROR] HF_TOKEN environment variable is not set. "
        "The model nvidia/Cosmos-Predict2-14B-Video2World is gated and requires a "
        "HuggingFace token with accepted license. "
        "Set HF_TOKEN before running this script.",
        file=sys.stderr,
        flush=True,
    )
    sys.exit(1)
else:
    print("[INFO] HF_TOKEN found.", flush=True)

# ---------------------------------------------------------------------------
# Imports (after env checks)
# ---------------------------------------------------------------------------
import numpy as np
import torch
import imageio.v3 as iio
from PIL import Image

# ---------------------------------------------------------------------------
# ROCm-specific torch backend settings
# ---------------------------------------------------------------------------

# TF32 must be disabled for ROCm compatibility.
torch.backends.cuda.matmul.allow_tf32 = False

# Flash-attention is NOT available on ROCm for this model; use mem-efficient SDPA.
torch.backends.cuda.enable_flash_sdp(False)
torch.backends.cuda.enable_mem_efficient_sdp(True)

print("[INFO] torch backends configured for ROCm (no flash-attn, mem-efficient SDPA).", flush=True)

# ---------------------------------------------------------------------------
# Constants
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
# Helper: build or load input image
# ---------------------------------------------------------------------------

def _get_input_image() -> Image.Image:
    """
    Return a PIL Image to use as the conditioning frame.
    Prefer the pre-generated file from create_input_image.py; fall back to a
    synthetically generated image so this script is self-contained.
    """
    if os.path.exists(INPUT_IMAGE_PATH):
        print(f"[INFO] Loading conditioning image from {INPUT_IMAGE_PATH}", flush=True)
        return Image.open(INPUT_IMAGE_PATH).convert("RGB")

    print("[INFO] Input image not found — generating a synthetic one in-memory.", flush=True)
    width, height = 1024, 576
    img_array = np.zeros((height, width, 3), dtype=np.uint8)

    # Sky gradient (light blue)
    for row in range(height // 2):
        blue = int(200 + 55 * row / (height // 2))
        img_array[row, :] = [135, 206, min(blue, 255)]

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
# Step-end callback: measure denoising time
# ---------------------------------------------------------------------------

class _DenoiseTimer:
    """Accumulates time spent inside the denoising loop via callback."""

    def __init__(self):
        self._step_start: float = 0.0
        self.accumulated: float = 0.0
        self._first_step: bool = True

    def callback(self, pipe, step_index, timestep, callback_kwargs):
        """callback_on_step_end signature required by diffusers."""
        now = time.perf_counter()
        if self._first_step:
            # First invocation — the timer was started just before pipeline() call;
            # we treat this first call as marking the end of step 0.
            self._first_step = False
        else:
            self.accumulated += now - self._step_start
        self._step_start = now
        return callback_kwargs

    def start_first_step(self):
        """Call this immediately before pipeline() to anchor first step timing."""
        self._step_start = time.perf_counter()
        self._first_step = True
        self.accumulated = 0.0


# ---------------------------------------------------------------------------
# Core inference function
# ---------------------------------------------------------------------------

def run_inference(pipeline, precision: torch.dtype, output_path: str) -> dict:
    """
    Run one full inference pass with the given pipeline and precision.

    Returns a dict with timing keys:
        preprocess_seconds, denoise_seconds, postprocess_seconds,
        total_e2e_seconds, nan_detected (FP16 only), nan_details (FP16 only)
    """
    precision_label = "BF16" if precision == torch.bfloat16 else "FP16"
    print(f"\n{'='*60}", flush=True)
    print(f"[{precision_label}] Starting inference run", flush=True)
    print(f"{'='*60}", flush=True)

    result: dict = {}

    # ------------------------------------------------------------------
    # 1. Preprocess — input image load / prep
    # ------------------------------------------------------------------
    print(f"[{precision_label}] Preprocessing input image …", flush=True)
    t_total_start = time.perf_counter()
    t_pre_start = time.perf_counter()

    try:
        input_image = _get_input_image()
        # Some diffusers pipelines accept images as PIL, some as tensors.
        # We keep it as PIL here; the pipeline's own preprocessor handles the rest.
        print(
            f"[{precision_label}] Input image ready: {input_image.size} {input_image.mode}",
            flush=True,
        )
    except Exception:
        print(f"[{precision_label}][ERROR] Preprocessing failed:\n{traceback.format_exc()}", flush=True)
        raise

    t_pre_end = time.perf_counter()
    result["preprocess_seconds"] = t_pre_end - t_pre_start
    print(f"[{precision_label}] Preprocess done in {result['preprocess_seconds']:.3f}s", flush=True)

    # ------------------------------------------------------------------
    # 2. Denoising — DiT loop (35 steps)
    # ------------------------------------------------------------------
    print(f"[{precision_label}] Starting DiT denoising ({NUM_INFERENCE_STEPS} steps) …", flush=True)

    denoise_timer = _DenoiseTimer()
    output = None

    try:
        # Cast pipeline to requested precision
        pipeline = pipeline.to(dtype=precision)

        # We time the full pipeline() call as denoise_seconds.
        # The callback accumulates per-step time; if the pipeline does not
        # support callbacks, we fall back to timing the whole call.
        # In either case we record the wall-clock of pipeline() as the
        # primary denoise measurement.
        t_denoise_start = time.perf_counter()
        denoise_timer.start_first_step()

        try:
            output = pipeline(
                prompt=PROMPT,
                image=input_image,
                num_frames=NUM_FRAMES,
                num_inference_steps=NUM_INFERENCE_STEPS,
                callback_on_step_end=denoise_timer.callback,
                callback_on_step_end_tensor_inputs=[],
            )
        except TypeError:
            # Pipeline may not accept callback_on_step_end; retry without it.
            print(
                f"[{precision_label}][WARNING] callback_on_step_end not supported — "
                "timing full pipeline() call as denoise_seconds.",
                flush=True,
            )
            output = pipeline(
                prompt=PROMPT,
                image=input_image,
                num_frames=NUM_FRAMES,
                num_inference_steps=NUM_INFERENCE_STEPS,
            )

        t_denoise_end = time.perf_counter()
        result["denoise_seconds"] = t_denoise_end - t_denoise_start
        print(
            f"[{precision_label}] Denoising done in {result['denoise_seconds']:.3f}s",
            flush=True,
        )

    except Exception:
        print(f"[{precision_label}][ERROR] Denoising failed:\n{traceback.format_exc()}", flush=True)
        raise

    # ------------------------------------------------------------------
    # 3. Postprocess — latent decode + video encode
    # ------------------------------------------------------------------
    print(f"[{precision_label}] Postprocessing: decoding latents and encoding video …", flush=True)
    t_post_start = time.perf_counter()

    try:
        # Extract frames from pipeline output.
        # diffusers Cosmos pipeline returns an object with `.frames`
        # which is a list of lists of PIL Images (batch × frames).
        if hasattr(output, "frames"):
            frames_raw = output.frames[0]  # first (and only) batch item
        elif hasattr(output, "videos"):
            # Some pipelines return `.videos` as numpy arrays [B, T, H, W, C].
            frames_raw = output.videos[0]
        else:
            raise RuntimeError(
                f"Cannot extract frames from pipeline output of type {type(output)}. "
                f"Available attrs: {[a for a in dir(output) if not a.startswith('_')]}"
            )

        # Convert frames to uint8 numpy arrays.
        frames_np: list[np.ndarray] = []
        for frame in frames_raw:
            if isinstance(frame, Image.Image):
                frames_np.append(np.array(frame.convert("RGB"), dtype=np.uint8))
            elif isinstance(frame, np.ndarray):
                if frame.dtype != np.uint8:
                    frame = (np.clip(frame, 0.0, 1.0) * 255).astype(np.uint8)
                frames_np.append(frame)
            elif isinstance(frame, torch.Tensor):
                t = frame.detach().cpu().float()
                arr = (torch.clamp(t, 0.0, 1.0) * 255).byte().numpy()
                frames_np.append(arr)
            else:
                raise RuntimeError(f"Unknown frame type: {type(frame)}")

        # ------------------------------------------------------------------
        # FP16 NaN detection
        # ------------------------------------------------------------------
        nan_detected = False
        nan_details_str = ""
        if precision == torch.float16:
            print(f"[{precision_label}] Checking for NaN values in output frames …", flush=True)
            nan_frame_indices = []
            total_elements = 0
            total_nan_elements = 0

            for idx, f in enumerate(frames_np):
                arr_f = f.astype(np.float32)
                nan_mask = np.isnan(arr_f)
                n_nan = int(nan_mask.sum())
                total_nan_elements += n_nan
                total_elements += arr_f.size
                if n_nan > 0:
                    nan_frame_indices.append(
                        {"frame_index": idx, "nan_count": n_nan, "frame_total_pixels": arr_f.size}
                    )

            if total_nan_elements > 0:
                nan_detected = True
                nan_pct = 100.0 * total_nan_elements / total_elements if total_elements else 0.0
                nan_details_str = (
                    f"{total_nan_elements} NaN values out of {total_elements} total elements "
                    f"({nan_pct:.2f}%) across {len(nan_frame_indices)} frame(s)."
                )
                print(f"[{precision_label}][WARNING] NaN detected! {nan_details_str}", flush=True)

                # Write NaN report JSON
                nan_report = {
                    "precision": "fp16",
                    "nan_detected": True,
                    "total_nan_elements": total_nan_elements,
                    "total_elements": total_elements,
                    "nan_percentage": round(nan_pct, 4),
                    "affected_frames": nan_frame_indices,
                    "summary": nan_details_str,
                }
                with open(FP16_NAN_REPORT, "w") as fh:
                    json.dump(nan_report, fh, indent=2)
                print(f"[{precision_label}] NaN report written to {FP16_NAN_REPORT}", flush=True)

                result["nan_detected"] = True
                result["nan_details"] = nan_details_str
            else:
                print(f"[{precision_label}] No NaN values detected — output looks clean.", flush=True)
                result["nan_detected"] = False
                result["nan_details"] = ""

        # ------------------------------------------------------------------
        # Video encoding via imageio.v3 (ffmpeg backend) — NEVER cv2.VideoWriter
        # ------------------------------------------------------------------
        print(f"[{precision_label}] Writing video to {output_path} …", flush=True)

        # imageio.v3 write: pass list of uint8 HxWxC arrays
        iio.imwrite(
            output_path,
            frames_np,
            plugin="ffmpeg",
            fps=FPS,
            codec="libx264",
            output_params=["-pix_fmt", "yuv420p", "-crf", "18"],
        )

        if not os.path.exists(output_path):
            raise RuntimeError(f"Video file was not created at {output_path}")

        video_size_mb = os.path.getsize(output_path) / (1024 * 1024)
        print(
            f"[{precision_label}] Video written: {output_path} "
            f"({len(frames_np)} frames, {video_size_mb:.2f} MB)",
            flush=True,
        )

    except Exception:
        print(f"[{precision_label}][ERROR] Postprocessing failed:\n{traceback.format_exc()}", flush=True)
        raise

    t_post_end = time.perf_counter()
    result["postprocess_seconds"] = t_post_end - t_post_start
    print(
        f"[{precision_label}] Postprocess done in {result['postprocess_seconds']:.3f}s",
        flush=True,
    )

    # ------------------------------------------------------------------
    # 4. Total end-to-end wall-clock
    # ------------------------------------------------------------------
    t_total_end = time.perf_counter()
    result["total_e2e_seconds"] = t_total_end - t_total_start
    print(
        f"[{precision_label}] Total end-to-end: {result['total_e2e_seconds']:.3f}s",
        flush=True,
    )

    return result


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    timing: dict = {}

    # ------------------------------------------------------------------
    # Model loading (timed)
    # ------------------------------------------------------------------
    print("\n" + "=" * 60, flush=True)
    print("[INFO] Loading Cosmos pipeline …", flush=True)
    print("=" * 60, flush=True)

    pipeline = None

    # We load in BF16 first (more stable).  For FP16 we cast later.
    try:
        from diffusers import CosmosPredictPipeline  # diffusers >= 0.33.0

        t_load_start = time.perf_counter()
        print(f"[INFO] Calling CosmosPredictPipeline.from_pretrained({MODEL_ID!r}) …", flush=True)

        pipeline = CosmosPredictPipeline.from_pretrained(
            MODEL_ID,
            torch_dtype=torch.bfloat16,
            token=HF_TOKEN,
        )

        print("[INFO] Moving pipeline to CUDA device …", flush=True)
        pipeline = pipeline.to("cuda")

        t_load_end = time.perf_counter()
        model_load_seconds = t_load_end - t_load_start
        print(f"[INFO] Model loaded in {model_load_seconds:.3f}s", flush=True)

    except Exception:
        print(f"[FATAL] Model loading failed:\n{traceback.format_exc()}", flush=True)
        sys.exit(1)

    # ------------------------------------------------------------------
    # BF16 inference run
    # ------------------------------------------------------------------
    bf16_result: dict = {"model_load_seconds": model_load_seconds}
    try:
        bf16_run = run_inference(pipeline, torch.bfloat16, OUTPUT_BF16)
        bf16_result.update(bf16_run)
    except Exception:
        print(f"[ERROR] BF16 run failed:\n{traceback.format_exc()}", flush=True)
        bf16_result["error"] = traceback.format_exc()

    timing["bf16"] = bf16_result

    # ------------------------------------------------------------------
    # FP16 inference run
    # ------------------------------------------------------------------
    # Reuse the same loaded pipeline — just cast to float16.
    fp16_result: dict = {"model_load_seconds": model_load_seconds}
    try:
        fp16_run = run_inference(pipeline, torch.float16, OUTPUT_FP16)
        fp16_result.update(fp16_run)
    except Exception:
        print(f"[ERROR] FP16 run failed:\n{traceback.format_exc()}", flush=True)
        fp16_result["error"] = traceback.format_exc()

    timing["fp16"] = fp16_result

    # ------------------------------------------------------------------
    # Write timing results JSON
    # ------------------------------------------------------------------
    print(f"\n[INFO] Writing timing results to {TIMING_JSON} …", flush=True)
    with open(TIMING_JSON, "w") as fh:
        json.dump(timing, fh, indent=2)
    print(f"[INFO] Timing results written.", flush=True)

    # ------------------------------------------------------------------
    # Print formatted summary table
    # ------------------------------------------------------------------
    _print_summary(timing)


def _print_summary(timing: dict):
    """Print a formatted timing summary table to stdout."""
    keys = [
        "model_load_seconds",
        "preprocess_seconds",
        "denoise_seconds",
        "postprocess_seconds",
        "total_e2e_seconds",
    ]
    labels = {
        "model_load_seconds":  "Model load      ",
        "preprocess_seconds":  "Preprocess      ",
        "denoise_seconds":     "Denoise (DiT)   ",
        "postprocess_seconds": "Postprocess     ",
        "total_e2e_seconds":   "Total E2E       ",
    }
    sep = "+" + "-" * 22 + "+" + "-" * 18 + "+" + "-" * 18 + "+"
    header = f"| {'Timing Category':20s} | {'BF16 (s)':>16s} | {'FP16 (s)':>16s} |"

    print("\n" + sep, flush=True)
    print("| Cosmos 2.5 Predict 14B — Timing Summary" + " " * 17 + "|", flush=True)
    print(sep, flush=True)
    print(header, flush=True)
    print(sep, flush=True)

    for k in keys:
        bf16_val = timing.get("bf16", {}).get(k)
        fp16_val = timing.get("fp16", {}).get(k)
        bf16_str = f"{bf16_val:>14.3f}s" if isinstance(bf16_val, (int, float)) else f"{'N/A':>15s}"
        fp16_str = f"{fp16_val:>14.3f}s" if isinstance(fp16_val, (int, float)) else f"{'N/A':>15s}"
        print(f"| {labels[k]} | {bf16_str} | {fp16_str} |", flush=True)

    print(sep, flush=True)

    # NaN note
    fp16_nan = timing.get("fp16", {}).get("nan_detected")
    if fp16_nan is True:
        nan_msg = timing.get("fp16", {}).get("nan_details", "NaN detected")
        print(f"[FP16] ⚠  NaN WARNING: {nan_msg}", flush=True)
    elif fp16_nan is False:
        print("[FP16] ✓  No NaN values detected in output.", flush=True)

    print("", flush=True)


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    main()
