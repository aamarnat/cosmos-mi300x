"""run_inference_fp16.py – Main entry point for Cosmos 2.5 Predict 14B inference."""
# ROCm/HIP shim MUST be applied before any framework or model imports.
from rocm_compat import apply_shim; apply_shim()  # noqa: E702

import time  # noqa: E402
import sys  # noqa: E402
import json  # noqa: E402
import os  # noqa: E402

import torch  # noqa: E402

import inference_utils  # noqa: E402
import synthetic_image  # noqa: E402
import preprocess  # noqa: E402
import postprocess  # noqa: E402

# ---------------------------------------------------------------------------
# Subtask A — CLI, model loading
# ---------------------------------------------------------------------------

_PRECISION_TO_DTYPE: dict[str, torch.dtype] = {
    "fp16": torch.float16,
    "bf16": torch.bfloat16,
}

_DEFAULT_NUM_FRAMES = 24
_DEFAULT_DT = 0.2


def load_model(checkpoint_dir: str, precision: str):
    """Load Cosmos 2.5 Predict 14B onto cuda:0 with the requested *precision*.

    Returns (model, dtype).  Raises ValueError on unknown precision or if the
    loaded parameters' dtype does not match.
    """
    if precision not in _PRECISION_TO_DTYPE:
        raise ValueError(
            f"Unknown precision {precision!r}; supported: {list(_PRECISION_TO_DTYPE)}"
        )
    expected_dtype = _PRECISION_TO_DTYPE[precision]

    # Official Cosmos API from the cloned repo (shim already applied above).
    from cosmos_predict2 import Cosmos25Predict14B  # type: ignore[import]

    print(f"[load_model] Loading checkpoint from {checkpoint_dir!r} …")
    model = Cosmos25Predict14B(checkpoint_dir=checkpoint_dir)
    model = model.to(device="cuda:0", dtype=expected_dtype)

    # Strict dtype validation – no silent precision degradation.
    actual_dtype = next(model.parameters()).dtype
    if actual_dtype != expected_dtype:
        raise ValueError(
            f"dtype mismatch: expected {expected_dtype}, got {actual_dtype}"
        )

    print(f"[load_model] Model ready on cuda:0 ({expected_dtype}).")
    return model, expected_dtype


# ---------------------------------------------------------------------------
# Subtask B — run_inference
# ---------------------------------------------------------------------------


def run_inference(model, input_tensor: torch.Tensor,
                  num_frames: int = _DEFAULT_NUM_FRAMES,
                  dt: float = _DEFAULT_DT) -> torch.Tensor:
    """Run the model's denoising/generation pass and return the video tensor.

    Raises ValueError if *input_tensor* is not 4-D or the output frame count
    does not equal *num_frames*.
    """
    input_tensor = input_tensor.to("cuda:0")

    if input_tensor.ndim != 4:
        raise ValueError(
            f"input_tensor must be 4-D (N,C,H,W), got {input_tensor.ndim}-D"
        )

    print(f"[run_inference] Generating {num_frames} frames (dt={dt}) …")
    with torch.no_grad():
        video_tensor = model.generate(
            conditioning_image=input_tensor,
            num_frames=num_frames,
            dt=dt,
        )

    # Determine actual frame count from the output tensor.
    # Accepted layouts: (B,C,T,H,W)→T at dim 2, (C,T,H,W)→T at dim 1.
    if video_tensor.ndim == 5:
        actual_frames = video_tensor.shape[2]
    elif video_tensor.ndim == 4:
        actual_frames = video_tensor.shape[1]
    else:
        actual_frames = video_tensor.shape[0]

    if actual_frames != num_frames:
        raise ValueError(
            f"Expected {num_frames} output frames, got {actual_frames}"
        )

    return video_tensor


# ---------------------------------------------------------------------------
# Subtask C — main() orchestration with timing
# ---------------------------------------------------------------------------


def main() -> None:
    """Parse arguments, run the full pipeline, emit timing JSON + summary."""
    args = inference_utils.parse_args()
    inference_utils.ensure_output_dir(args.output_dir)

    # 1. Model loading ──────────────────────────────────────────────────────
    t0 = time.perf_counter()
    model, dtype = load_model(args.checkpoint_dir, args.precision)
    model_load_s = time.perf_counter() - t0

    # 2. Image loading + preprocessing ─────────────────────────────────────
    t0 = time.perf_counter()
    pil_image = synthetic_image.load_or_generate_image(args.input_image)
    input_tensor, _ = preprocess.preprocess_image(pil_image, dtype=dtype)
    preprocess_s = time.perf_counter() - t0

    # 3. Denoising ─────────────────────────────────────────────────────────
    t0 = time.perf_counter()
    video_tensor = run_inference(model, input_tensor,
                                 num_frames=_DEFAULT_NUM_FRAMES,
                                 dt=_DEFAULT_DT)
    denoise_s = time.perf_counter() - t0

    # 4. Postprocessing + save (includes frame-count verification) ─────────
    t0 = time.perf_counter()
    frames = postprocess.tensor_to_frames(video_tensor)
    saved_path = postprocess.save_video(frames, output_dir=args.output_dir)
    postprocess_s = time.perf_counter() - t0

    # 5. Aggregate timing ──────────────────────────────────────────────────
    total_s = model_load_s + preprocess_s + denoise_s + postprocess_s

    timing = {
        "model_load_s": model_load_s,
        "preprocess_s": preprocess_s,
        "denoise_s": denoise_s,
        "postprocess_s": postprocess_s,
        "total_s": total_s,
    }

    timing_path = os.path.join(args.output_dir, f"timing_{args.precision}.json")
    with open(timing_path, "w") as fh:
        json.dump(timing, fh, indent=2)

    # 6. Summary ───────────────────────────────────────────────────────────
    print(f"\n[postprocess] Video saved to {saved_path}")
    print("── Timing summary ──────────────────────────────────────")
    for key, val in timing.items():
        print(f"  {key:<16s}: {val:.3f}s")
    print(f"  Timing written to {timing_path}")
    print("────────────────────────────────────────────────────────")


if __name__ == "__main__":
    main()
