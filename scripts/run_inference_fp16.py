"""run_inference_fp16.py – Main entry point for Cosmos 2.5 Predict 14B inference."""
# ROCm/HIP shim MUST be applied before any framework or model imports.
from rocm_compat import apply_shim; apply_shim()  # noqa: E702

import os

import torch

import inference_utils
import synthetic_image
import preprocess
import postprocess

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
    dtype = _PRECISION_TO_DTYPE[precision]

    # Official Cosmos API from the cloned repo (shim already applied above).
    from cosmos_predict2 import Cosmos25Predict14B  # type: ignore[import]

    print(f"[load_model] Loading checkpoint from {checkpoint_dir!r} …")
    model = Cosmos25Predict14B(checkpoint_dir=checkpoint_dir)
    model = model.to(device="cuda:0", dtype=dtype)

    # Strict dtype validation – no silent precision degradation.
    actual_dtype = next(model.parameters()).dtype
    if actual_dtype != dtype:
        raise ValueError(
            f"dtype mismatch: expected {dtype}, got {actual_dtype}"
        )

    print(f"[load_model] Model ready on cuda:0 ({dtype}).")
    return model, dtype


def run_inference(model, input_tensor: torch.Tensor,
                  num_frames: int = _DEFAULT_NUM_FRAMES,
                  dt: float = _DEFAULT_DT) -> torch.Tensor:
    """Run the model's denoising/generation pass and return the video tensor."""
    input_tensor = input_tensor.to("cuda:0")

    print(f"[run_inference] Generating {num_frames} frames (dt={dt}) …")
    with torch.no_grad():
        video_tensor = model.generate(
            conditioning_image=input_tensor,
            num_frames=num_frames,
            dt=dt,
        )
    return video_tensor


def main() -> None:
    """Parse arguments, run the full pipeline, emit timing JSON + summary."""
    args = inference_utils.parse_args()
    inference_utils.ensure_output_dir(args.output_dir)

    # 1. Model loading
    with inference_utils.TimingContext() as t_model:
        model, dtype = load_model(args.checkpoint_dir, args.precision)
    model_load_s = t_model.elapsed

    # 2. Image loading + preprocessing
    with inference_utils.TimingContext() as t_pre:
        pil_image = synthetic_image.load_or_generate_image(args.input_image)
        input_tensor, _ = preprocess.preprocess_image(pil_image, dtype=dtype)
    preprocess_s = t_pre.elapsed

    # 3. Denoising
    with inference_utils.TimingContext() as t_denoise:
        video_tensor = run_inference(model, input_tensor,
                                     num_frames=_DEFAULT_NUM_FRAMES,
                                     dt=_DEFAULT_DT)
    denoise_s = t_denoise.elapsed

    # 4. Postprocessing + save
    with inference_utils.TimingContext() as t_post:
        frames = postprocess.tensor_to_frames(video_tensor)
        saved_path = postprocess.save_video(frames, output_dir=args.output_dir)
    postprocess_s = t_post.elapsed

    # 5. Aggregate timing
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

    # 6. Summary
    print(f"\n[postprocess] Video saved to {saved_path}")
    print("── Timing summary ──────────────────────────────────────")
    for key, val in timing.items():
        print(f"  {key:<16s}: {val:.3f}s")
    print(f"  Timing written to {timing_path}")
    print("────────────────────────────────────────────────────────")


if __name__ == "__main__":
    main()
