# run_inference_fp16.py – Main entry point for Cosmos 2.5 Predict 14B FP16 inference.
# ROCm/HIP shim MUST be applied before any framework or model imports.
from rocm_compat import apply_shim; apply_shim()

import os
import sys

import torch

import inference_utils
import synthetic_image
import preprocess
import postprocess

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

_PRECISION_TO_DTYPE: dict[str, torch.dtype] = {
    "fp16": torch.float16,
    "bf16": torch.bfloat16,
}

_DEFAULT_NUM_FRAMES = 24
_DEFAULT_DT = 0.2


# ---------------------------------------------------------------------------
# Model loading
# ---------------------------------------------------------------------------

def load_model(checkpoint_dir: str, precision: str):
    """Load Cosmos 2.5 Predict 14B and move it to cuda:0 with *precision* dtype.

    Args:
        checkpoint_dir: Path to the directory that holds the Cosmos checkpoint.
        precision:      One of ``"fp16"`` or ``"bf16"``.

    Returns:
        Tuple ``(model, dtype)`` where *dtype* is the resolved ``torch.dtype``.

    Raises:
        ValueError: If *precision* is unrecognised or the loaded model's
                    parameter dtype does not match the requested dtype.
    """
    if precision not in _PRECISION_TO_DTYPE:
        raise ValueError(
            f"Unknown precision {precision!r}. "
            f"Supported values: {list(_PRECISION_TO_DTYPE)}"
        )
    dtype = _PRECISION_TO_DTYPE[precision]

    # Import the official Cosmos API from the cloned repo.  The repo root is
    # expected to be on sys.path or installed as a package via the project
    # setup; the shim above has already been applied.
    from cosmos_predict2 import Cosmos25Predict14B  # type: ignore[import]

    print(f"[load_model] Loading Cosmos 2.5 Predict 14B from {checkpoint_dir!r} ...")
    model = Cosmos25Predict14B(checkpoint_dir=checkpoint_dir)

    # Move to the target device and cast to the requested dtype.
    model = model.to(device="cuda:0", dtype=dtype)

    # Strict dtype validation – no silent precision degradation.
    actual_dtype = next(model.parameters()).dtype
    if actual_dtype != dtype:
        raise ValueError(
            f"dtype mismatch after model.to(): expected {dtype}, got {actual_dtype}. "
            "Check that the checkpoint and precision flag are compatible."
        )

    print(f"[load_model] Model ready on cuda:0 with dtype={dtype}.")
    return model, dtype


# ---------------------------------------------------------------------------
# Inference
# ---------------------------------------------------------------------------

def run_inference(
    model,
    input_tensor: torch.Tensor,
    num_frames: int = _DEFAULT_NUM_FRAMES,
    dt: float = _DEFAULT_DT,
) -> torch.Tensor:
    """Run Cosmos denoising/generation to produce *num_frames* video frames.

    Args:
        model:        Loaded Cosmos 2.5 Predict 14B model.
        input_tensor: Preprocessed conditioning image tensor ``(1, C, H, W)``.
        num_frames:   Number of output frames to generate (default: 24).
        dt:           Denoising step size (default: 0.2).

    Returns:
        Video tensor on CPU with shape ``(1, C, T, H, W)`` or compatible layout
        accepted by :func:`postprocess.tensor_to_frames`.
    """
    input_tensor = input_tensor.to("cuda:0")

    print(f"[run_inference] Denoising {num_frames} frames at dt={dt} …")
    with torch.no_grad():
        video_tensor = model.generate(
            conditioning_image=input_tensor,
            num_frames=num_frames,
            dt=dt,
        )

    return video_tensor


# ---------------------------------------------------------------------------
# Orchestration
# ---------------------------------------------------------------------------

def main() -> None:
    """Parse arguments, run the full inference pipeline, and save outputs."""
    args = inference_utils.parse_args()

    inference_utils.ensure_output_dir(args.output_dir)

    # 1. Model loading -------------------------------------------------------
    with inference_utils.TimingContext() as t_model:
        model, dtype = load_model(args.checkpoint_dir, args.precision)
    model_load_s = t_model.elapsed
    print(f"[timing] model_load_s = {model_load_s:.3f}s")

    # 2. Image loading + preprocessing ---------------------------------------
    with inference_utils.TimingContext() as t_pre:
        pil_image = synthetic_image.load_or_generate_image(args.input_image)
        input_tensor, _ = preprocess.preprocess_image(pil_image, dtype=dtype)
    preprocess_s = t_pre.elapsed
    print(f"[timing] preprocess_s = {preprocess_s:.3f}s")

    # 3. Denoising -----------------------------------------------------------
    with inference_utils.TimingContext() as t_denoise:
        video_tensor = run_inference(
            model,
            input_tensor,
            num_frames=_DEFAULT_NUM_FRAMES,
            dt=_DEFAULT_DT,
        )
    denoise_s = t_denoise.elapsed
    print(f"[timing] denoise_s    = {denoise_s:.3f}s")

    # 4. Postprocessing + save -----------------------------------------------
    with inference_utils.TimingContext() as t_post:
        frames = postprocess.tensor_to_frames(video_tensor)
        saved_path = postprocess.save_video(frames, output_dir=args.output_dir)
    postprocess_s = t_post.elapsed
    print(f"[timing] postprocess_s = {postprocess_s:.3f}s")
    print(f"[postprocess] Video saved to {saved_path}")

    # 5. Aggregate timing ----------------------------------------------------
    total_s = model_load_s + preprocess_s + denoise_s + postprocess_s

    timing = {
        "model_load_s": model_load_s,
        "preprocess_s": preprocess_s,
        "denoise_s": denoise_s,
        "postprocess_s": postprocess_s,
        "total_s": total_s,
    }

    timing_path = os.path.join(args.output_dir, "timing_fp16.json")
    inference_utils.save_timing(timing, timing_path)

    # 6. Human-readable summary ----------------------------------------------
    print("\n── Timing summary ──────────────────────────────────────")
    for key, val in timing.items():
        print(f"  {key:<16s}: {val:.3f}s")
    print(f"  Timing written to {timing_path}")
    print("────────────────────────────────────────────────────────")


if __name__ == "__main__":
    main()
