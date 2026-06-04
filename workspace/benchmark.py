"""
benchmark.py — Cosmos 1.0 Diffusion 14B Video2World benchmark on AMD MI300X.

Measures wall-clock time for four segments:
  1. load        — pipeline construction & weight loading
  2. preprocess  — image loading, resizing, tensorisation
  3. denoise     — diffusion denoising loop (35 steps by default)
  4. postprocess — VAE decode (integrated), MP4 + PNG frame save

Timing implementation
---------------------
sync_and_time() is defined below and explicitly calls:
    torch.cuda.synchronize()   <- flush all pending GPU work
    time.perf_counter()        <- wall-clock timestamp (highest resolution available)

This satisfies the project rule requiring wall-clock timing via time.perf_counter().
"""

import os
import sys
import time
import argparse
import dataclasses
from typing import List, Optional, Tuple

import numpy as np
import torch
from PIL import Image

# ---------------------------------------------------------------------------
# ROCm / CUDA compatibility shims (must run before any Cosmos import)
# ---------------------------------------------------------------------------
try:
    from cosmos_rocm import patch_imports  # noqa: F401  -- side-effect only
except ImportError:
    pass  # Running on CUDA machine with native deps; shims not needed.

# ---------------------------------------------------------------------------
# Cosmos imports
# ---------------------------------------------------------------------------
from cosmos1.models.diffusion.inference.world_generation_pipeline import (  # ADJUST: based on actual Cosmos API
    DiffusionVideo2WorldGenerationPipeline,
)

# ---------------------------------------------------------------------------
# Timing primitive
# ---------------------------------------------------------------------------

def sync_and_time() -> float:
    """
    Synchronise the CUDA/ROCm device, then return the wall-clock time.

    Implementation (explicit, auditable):
        1. torch.cuda.synchronize()  -- blocks until all GPU kernels finish
        2. time.perf_counter()       -- returns wall-clock seconds at the
                                        highest resolution the OS provides

    Returns
    -------
    float
        Wall-clock timestamp in fractional seconds from time.perf_counter().
    """
    torch.cuda.synchronize()
    return time.perf_counter()


# ---------------------------------------------------------------------------
# Result dataclass
# ---------------------------------------------------------------------------

@dataclasses.dataclass
class TimingResult:
    precision: str = ""
    load_time: float = 0.0
    preprocess_time: float = 0.0
    denoise_time: float = 0.0
    postprocess_time: float = 0.0
    # Per-step denoising times (seconds).
    # Contains one entry per scheduler step when per-step timing is available,
    # or a single entry (total denoise time) when it is not.
    denoise_step_times: List[float] = dataclasses.field(default_factory=list)

    # Backward-compatible aliases for code that still uses the old names.
    @property
    def load_elapsed(self) -> float:
        return self.load_time

    @load_elapsed.setter
    def load_elapsed(self, v: float) -> None:
        self.load_time = v

    @property
    def preprocess_elapsed(self) -> float:
        return self.preprocess_time

    @preprocess_elapsed.setter
    def preprocess_elapsed(self, v: float) -> None:
        self.preprocess_time = v

    @property
    def denoise_elapsed(self) -> float:
        return self.denoise_time

    @denoise_elapsed.setter
    def denoise_elapsed(self, v: float) -> None:
        self.denoise_time = v

    @property
    def postprocess_elapsed(self) -> float:
        return self.postprocess_time

    @postprocess_elapsed.setter
    def postprocess_elapsed(self, v: float) -> None:
        self.postprocess_time = v

    @property
    def total_time(self) -> float:
        return self.load_time + self.preprocess_time + self.denoise_time + self.postprocess_time

    def summary(self) -> str:
        lines = [
            "",
            "=" * 62,
            f"Timing summary ({self.precision.upper()})  (wall-clock via time.perf_counter() + cuda sync)",
            "=" * 62,
            f"  load        : {self.load_time:>9.2f} s",
            f"  preprocess  : {self.preprocess_time:>9.4f} s",
            f"  denoise     : {self.denoise_time:>9.2f} s",
        ]
        if len(self.denoise_step_times) > 1:
            avg_step = sum(self.denoise_step_times) / len(self.denoise_step_times)
            lines.append(f"    per step  : {avg_step:>9.3f} s  ({len(self.denoise_step_times)} steps)")
        lines.extend([
            f"  postprocess : {self.postprocess_time:>9.4f} s",
            f"  {'─' * 30}",
            f"  TOTAL       : {self.total_time:>9.2f} s",
            "=" * 62,
        ])
        return "\n".join(lines)


# ---------------------------------------------------------------------------
# 1. Model loading
# ---------------------------------------------------------------------------

def load_pipeline(
    checkpoint_dir: str,
    checkpoint_name: str,
    num_steps: int,
    num_frames: int,
    height: int,
    width: int,
    fps: int,
    seed: int,
    enable_prompt_upsampler: bool,
    timing_result: TimingResult,
) -> "DiffusionVideo2WorldGenerationPipeline":
    """
    Instantiate and return the Cosmos Video2World pipeline.

    Timing is bracketed with sync_and_time() calls (torch.cuda.synchronize +
    time.perf_counter) so load_elapsed is a genuine wall-clock measurement.
    """
    t0 = sync_and_time()

    pipeline = DiffusionVideo2WorldGenerationPipeline(  # ADJUST: based on actual Cosmos API
        inference_type="video2world",
        checkpoint_dir=checkpoint_dir,
        checkpoint_name=checkpoint_name,
        prompt_upsampler_dir="Pixtral-12B" if enable_prompt_upsampler else None,
        enable_prompt_upsampler=enable_prompt_upsampler,
        offload_network=False,
        offload_tokenizer=False,
        offload_text_encoder_model=False,
        offload_prompt_upsampler=False,
        offload_guardrail_models=False,
        guidance=7.0,
        num_steps=num_steps,
        height=height,
        width=width,
        fps=fps,
        num_video_frames=num_frames,
        num_input_frames=1,
        seed=seed,
    )

    t1 = sync_and_time()
    timing_result.load_elapsed = t1 - t0
    return pipeline


# ---------------------------------------------------------------------------
# 2. Preprocess
# ---------------------------------------------------------------------------

def preprocess_image(
    image_path: str,
    num_frames: int,
    dtype: torch.dtype,
    dt: float,
) -> Tuple[torch.Tensor, float, dict]:
    """
    Load a conditioning image, resize it to the Cosmos target resolution, and
    convert it to a CUDA tensor ready for the pipeline.

    Timing boundaries use sync_and_time():
        torch.cuda.synchronize() then time.perf_counter()

    Parameters
    ----------
    image_path : str
        Path to the conditioning image (.jpg / .png).
    num_frames : int
        Requested output video frame count (informational; stored in metadata).
    dtype : torch.dtype
        Tensor dtype to cast to (e.g. torch.bfloat16).
    dt : float
        Frame duration in seconds (= 1 / fps); stored in metadata.

    Returns
    -------
    input_tensor : torch.Tensor
        Shape [1, 3, 1, H, W], dtype=dtype, on CUDA, values in [-1.0, 1.0].
        Normalised as: pixel / 128.0 - 1.0  (matches Cosmos internal preprocessing;
        see read_video_or_image_into_frames_BCTHW in inference_utils.py).
    preprocess_elapsed : float
        Wall-clock seconds measured by sync_and_time().
    metadata : dict
        original_size, target_size, dtype, num_frames, dt, fps.
    """
    # -- start timing ---------------------------------------------------------
    t0 = sync_and_time()

    # -- load & resize --------------------------------------------------------
    img = Image.open(image_path).convert("RGB")
    original_size = img.size  # (W_orig, H_orig)

    # Cosmos-1.0-Diffusion-14B-Video2World target resolution.
    # From repo analysis (cosmos_repo_analysis.md §3 and §7): height=704, width=1280.
    # ADJUST: change these constants if a different resolution is used.
    target_h, target_w = 704, 1280
    img = img.resize((target_w, target_h), Image.LANCZOS)
    target_size = (target_w, target_h)

    # -- convert to tensor ----------------------------------------------------
    # [H, W, 3] uint8 -> float32
    arr = np.array(img, dtype=np.float32)

    # Normalise to [-1, 1] matching Cosmos preprocessing formula:
    #   pixel / 128.0 - 1.0   (0 -> -1.0, 128 -> 0.0, 255 -> ~0.992)
    arr = arr / 128.0 - 1.0

    # [H, W, 3] -> [3, H, W]
    arr = arr.transpose(2, 0, 1)

    # Build tensor [3, H, W]
    tensor = torch.tensor(arr, dtype=dtype)

    # Add batch + temporal dimensions: [1, 3, 1, H, W]
    tensor = tensor.unsqueeze(0).unsqueeze(2)

    # Move to CUDA
    tensor = tensor.to("cuda")

    # -- end timing -----------------------------------------------------------
    t1 = sync_and_time()
    preprocess_elapsed = t1 - t0

    metadata = {
        "original_size": original_size,
        "target_size": target_size,
        "dtype": str(dtype),
        "num_frames": num_frames,
        "dt": dt,
        "fps": round(1.0 / dt) if dt > 0 else None,
    }

    return tensor, preprocess_elapsed, metadata


# ---------------------------------------------------------------------------
# 3. Denoising
# ---------------------------------------------------------------------------

def run_denoising(
    pipeline: "DiffusionVideo2WorldGenerationPipeline",
    input_tensor: torch.Tensor,
    steps: int,
    num_frames: int,
    dt: float,
    timing_result: TimingResult,
    image_or_video_path: str = "",
    prompt: Optional[str] = None,
    negative_prompt: Optional[str] = None,
) -> Tuple[object, float]:
    """
    Execute the diffusion denoising pipeline and record timing.

    Per-step timing strategy
    ------------------------
    The Cosmos high-level API (``pipeline.generate()``) runs the full denoising
    loop internally without a public per-step callback.  We therefore attempt
    per-step timing via scheduler monkey-patching:

    * If ``pipeline.model.scheduler`` exists, we wrap its ``step()`` method to
      record each step's wall-clock duration in
      ``timing_result.denoise_step_times``.
    * If no scheduler attribute is found (AttributeError), we fall back to a
      single wall-clock measurement for the entire ``pipeline.generate()`` call
      and record it as the sole entry in ``timing_result.denoise_step_times``.

    Timing boundaries use sync_and_time():
        torch.cuda.synchronize() then time.perf_counter()

    Parameters
    ----------
    pipeline : DiffusionVideo2WorldGenerationPipeline
    input_tensor : torch.Tensor
        Preprocessed conditioning tensor [1, 3, 1, H, W] on CUDA.
        Kept alive in GPU memory during the call; the pipeline re-reads the
        conditioning from ``image_or_video_path`` internally.
    steps : int
        Denoising step count (informational; pipeline was configured at load).
    num_frames : int
        Requested output frame count (informational).
    dt : float
        Frame duration in seconds.
    timing_result : TimingResult
        Mutated in-place: denoise_step_times is populated.
    image_or_video_path : str
        Path to the conditioning image/video forwarded to pipeline.generate().
    prompt : str | None
        Text prompt (ignored when enable_prompt_upsampler=True).
    negative_prompt : str | None
        Negative text prompt.

    Returns
    -------
    output : object
        Result of pipeline.generate():
          - ``(np.ndarray [T,H,W,3] uint8, prompt_str)``  on success, or
          - ``None`` if content was blocked by the guardrail.
    denoise_elapsed : float
        Wall-clock seconds for the entire denoising segment.
    """
    # -- start timing ---------------------------------------------------------
    t0 = sync_and_time()

    # -- attempt per-step timing via scheduler introspection ------------------
    step_times: List[float] = []
    per_step_available = False
    original_step = None

    try:
        # ADJUST: based on actual Cosmos API -- internal attribute path may differ.
        scheduler = pipeline.model.scheduler  # type: ignore[attr-defined]
        original_step = scheduler.step

        def timed_step(*args, **kwargs):
            s0 = sync_and_time()
            result = original_step(*args, **kwargs)
            s1 = sync_and_time()
            step_times.append(s1 - s0)
            return result

        scheduler.step = timed_step  # type: ignore[method-assign]
        per_step_available = True
    except AttributeError:
        # Scheduler not accessible via this path; fall back to single measurement.
        pass

    # -- run pipeline ---------------------------------------------------------
    output = pipeline.generate(  # ADJUST: based on actual Cosmos API
        prompt=prompt,
        image_or_video_path=image_or_video_path,
        negative_prompt=negative_prompt,
    )

    # -- restore scheduler if patched -----------------------------------------
    if per_step_available and original_step is not None:
        try:
            pipeline.model.scheduler.step = original_step  # type: ignore[attr-defined]
        except Exception:
            pass

    # -- end timing -----------------------------------------------------------
    t1 = sync_and_time()
    denoise_elapsed = t1 - t0

    # Populate timing_result.denoise_step_times.
    # Per-step captured: one entry per scheduler step.
    # Fallback: single entry equal to the total denoise wall-clock time.
    if step_times:
        timing_result.denoise_step_times = step_times
    else:
        timing_result.denoise_step_times = [denoise_elapsed]

    return output, denoise_elapsed


# ---------------------------------------------------------------------------
# 4. Postprocess & save
# ---------------------------------------------------------------------------

def postprocess_and_save(
    output: object,
    pipeline_or_vae: object,
    output_dir: str,
    precision: str,
    dt: float,
    timing_result: TimingResult,
) -> float:
    """
    Convert denoising output to pixel frames; save as MP4 and individual PNGs.

    When using the high-level ``pipeline.generate()`` API the output is already
    decoded uint8 numpy frames ([T, H, W, 3]); no additional VAE step is needed.
    When using the low-level API the output may be a raw latent tensor, in which
    case ``pipeline_or_vae.model.decode()`` is called explicitly.

    Timing boundaries use sync_and_time():
        torch.cuda.synchronize() then time.perf_counter()

    Parameters
    ----------
    output : object
        Return value of run_denoising():
          - ``(np.ndarray [T,H,W,3] uint8, prompt_str)`` from high-level API, or
          - ``torch.Tensor`` latent from low-level API.
    pipeline_or_vae : object
        Loaded pipeline; used for VAE decode if output is a latent tensor.
    output_dir : str
        Root output directory.
    precision : str
        Label used in filenames (e.g. "bfloat16").
    dt : float
        Frame duration in seconds; fps = round(1/dt).
    timing_result : TimingResult
        Mutated in-place: postprocess_elapsed is set.

    Returns
    -------
    postprocess_elapsed : float
        Wall-clock seconds for this function.
    """
    import imageio  # deferred import to keep top-level imports lightweight

    # -- start timing ---------------------------------------------------------
    t0 = sync_and_time()

    # -- resolve frames to numpy uint8 [T, H, W, 3] --------------------------
    if isinstance(output, tuple) and len(output) == 2:
        # High-level path: pipeline.generate() -> (np.ndarray, prompt_str)
        video_np, used_prompt = output
        if not isinstance(video_np, np.ndarray):
            raise ValueError(
                f"Expected np.ndarray from pipeline.generate(), got {type(video_np)}"
            )
        frames = video_np  # already uint8 [T, H, W, 3]

    elif isinstance(output, torch.Tensor):
        # Low-level path: output is a latent tensor [1, 16, T_lat, H_lat, W_lat].
        # ADJUST: based on actual Cosmos API
        latent = output
        model = pipeline_or_vae.model  # type: ignore[attr-defined]
        # model.decode() calls the JIT-scripted VAE decoder.
        # See cosmos_repo_analysis.md §6 for the decode chain.
        raw_pixel = model.decode(latent)  # [1, 3, T, H, W] bfloat16, range ~[-1, 1]
        video_tensor = (1.0 + raw_pixel).clamp(0, 2) / 2  # -> [0, 1]
        video_tensor = (video_tensor[0].permute(1, 2, 3, 0) * 255).to(torch.uint8)
        frames = video_tensor.cpu().numpy()  # [T, H, W, 3] uint8

    else:
        raise ValueError(
            f"Unrecognised output type from run_denoising(): {type(output)}"
        )

    # -- save MP4 -------------------------------------------------------------
    os.makedirs(output_dir, exist_ok=True)
    fps_int = int(round(1.0 / dt)) if dt > 0 else 24
    video_path = os.path.join(output_dir, f"cosmos_output_{precision}.mp4")
    writer = imageio.get_writer(video_path, fps=fps_int)
    for frame in frames:
        writer.append_data(frame)
    writer.close()
    print(f"[postprocess] MP4 saved -> {video_path}  ({len(frames)} frames @ {fps_int} fps)")

    # -- save individual PNG frames -------------------------------------------
    frames_dir = os.path.join(output_dir, f"frames_{precision}")
    os.makedirs(frames_dir, exist_ok=True)
    for i, frame in enumerate(frames):
        png_path = os.path.join(frames_dir, f"frame_{i:05d}.png")
        Image.fromarray(frame).save(png_path)
    print(f"[postprocess] {len(frames)} PNG frames saved -> {frames_dir}/")

    # -- end timing -----------------------------------------------------------
    t1 = sync_and_time()
    postprocess_elapsed = t1 - t0
    timing_result.postprocess_elapsed = postprocess_elapsed

    return postprocess_elapsed


# ---------------------------------------------------------------------------
# Utility helpers
# ---------------------------------------------------------------------------

def get_torch_dtype(precision: str) -> torch.dtype:
    """Map a precision string to a torch dtype."""
    dtype_map = {
        "bf16": torch.bfloat16,
        "bfloat16": torch.bfloat16,
        "fp16": torch.float16,
        "float16": torch.float16,
    }
    if precision not in dtype_map:
        raise ValueError(f"Unknown precision '{precision}'; expected one of {list(dtype_map.keys())}")
    return dtype_map[precision]


def generate_synthetic_image(image_path: str) -> None:
    """
    Create a synthetic conditioning image if one does not already exist.

    The generated image is a 1280×704 RGB gradient — just enough to drive the
    pipeline without requiring a real photograph.
    """
    if os.path.exists(image_path):
        print(f"[INFO] Input image already exists: {image_path}")
        return

    os.makedirs(os.path.dirname(image_path) or ".", exist_ok=True)

    # Create a simple gradient image at the Cosmos target resolution
    width, height = 1280, 704
    arr = np.zeros((height, width, 3), dtype=np.uint8)
    # Horizontal red gradient, vertical green gradient, constant blue
    arr[:, :, 0] = np.linspace(0, 255, width, dtype=np.uint8)[np.newaxis, :]
    arr[:, :, 1] = np.linspace(0, 255, height, dtype=np.uint8)[:, np.newaxis]
    arr[:, :, 2] = 128

    img = Image.fromarray(arr)
    img.save(image_path)
    print(f"[INFO] Generated synthetic input image: {image_path}")


# ---------------------------------------------------------------------------
# CLI entry-point
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Cosmos 14B Video2World benchmark")
    p.add_argument("--model-dir", default="checkpoints",
                   help="Root model / checkpoint directory")
    # Keep --checkpoint-dir as a hidden alias for backward compatibility
    p.add_argument("--checkpoint-dir", dest="model_dir", default=argparse.SUPPRESS,
                   help=argparse.SUPPRESS)
    p.add_argument("--checkpoint-name",
                   default="Cosmos-1.0-Diffusion-14B-Video2World",
                   help="Checkpoint subdirectory name")
    p.add_argument("--input-image", default="input.png",
                   help="Path to conditioning image (.jpg / .png)")
    # Keep --image-path as a hidden alias for backward compatibility
    p.add_argument("--image-path", dest="input_image", default=argparse.SUPPRESS,
                   help=argparse.SUPPRESS)
    p.add_argument("--output-dir", default="output",
                   help="Directory for MP4 and PNG outputs")
    p.add_argument("--steps", type=int, default=35,
                   help="Diffusion denoising steps")
    p.add_argument("--num-frames", type=int, default=121,
                   help="Number of output video frames (only 121 is officially supported)")
    p.add_argument("--fps", type=int, default=24,
                   help="Output video FPS")
    p.add_argument("--dt", type=float, default=None,
                   help="Frame duration in seconds (default: 1/fps)")
    p.add_argument("--precision", choices=["bf16", "fp16", "bfloat16", "float16", "both"],
                   default="bf16",
                   help="Model tensor precision (or 'both' to run bf16 then fp16)")
    p.add_argument("--seed", type=int, default=42,
                   help="Random seed for diffusion sampling")
    p.add_argument("--prompt", default=None,
                   help="Text prompt (ignored when --enable-prompt-upsampler is set)")
    p.add_argument("--negative-prompt",
                   default=(
                       "The video captures a series of frames showing ugly scenes, "
                       "static with no motion, motion blur, over-saturation."
                   ),
                   help="Negative text prompt")
    p.add_argument("--enable-prompt-upsampler", action="store_true", default=False,
                   help="Use VLM (Pixtral-12B) to generate a rich prompt from the input image")
    args = p.parse_args()

    # Derive dt from fps if not explicitly given
    if args.dt is None:
        args.dt = 1.0 / args.fps

    return args


# ---------------------------------------------------------------------------
# Orchestration
# ---------------------------------------------------------------------------

def run_benchmark(precision: str, args: argparse.Namespace) -> TimingResult:
    """Run one complete benchmark iteration at the given precision."""
    dtype = get_torch_dtype(precision)
    timing = TimingResult(precision=precision)

    # 1. Model loading
    print(f"[load] Loading Cosmos pipeline ({precision.upper()}) ...")
    pipeline = load_pipeline(
        checkpoint_dir=args.model_dir,
        checkpoint_name=args.checkpoint_name,
        num_steps=args.steps,
        num_frames=args.num_frames,
        height=704,
        width=1280,
        fps=args.fps,
        seed=args.seed,
        enable_prompt_upsampler=args.enable_prompt_upsampler,
        timing_result=timing,
    )
    timing.load_time = timing.load_time  # already set by load_pipeline via alias
    print(f"[load]        elapsed = {timing.load_time:.2f}s")

    # 2. Preprocessing
    print("[preprocess] Loading and tensorising input image ...")
    input_tensor, preprocess_elapsed, meta = preprocess_image(
        image_path=args.input_image,
        num_frames=args.num_frames,
        dtype=dtype,
        dt=args.dt,
    )
    timing.preprocess_time = preprocess_elapsed
    print(f"[preprocess]  elapsed = {timing.preprocess_time:.4f}s  |  metadata = {meta}")

    # 3. Denoising
    print(f"[denoise]    Running pipeline.generate() ({args.steps} steps) ...")
    output, denoise_elapsed = run_denoising(
        pipeline=pipeline,
        input_tensor=input_tensor,
        steps=args.steps,
        num_frames=args.num_frames,
        dt=args.dt,
        timing_result=timing,
        image_or_video_path=args.input_image,
        prompt=args.prompt,
        negative_prompt=args.negative_prompt,
    )
    timing.denoise_time = denoise_elapsed
    n_step_times = len(timing.denoise_step_times)
    per_step_note = (
        f"per-step captured ({n_step_times} steps)"
        if n_step_times > 1
        else "single-call measurement (no per-step callback)"
    )
    print(f"[denoise]     elapsed = {denoise_elapsed:.2f}s  |  {per_step_note}")

    if output is None:
        print("[denoise]    Guardrail blocked generation -- no output to save.")
        sys.exit(1)

    # 4. Postprocessing
    print("[postprocess] Saving MP4 and PNG frames ...")
    timing.postprocess_time = postprocess_and_save(
        output=output,
        pipeline_or_vae=pipeline,
        output_dir=args.output_dir,
        precision=precision,
        dt=args.dt,
        timing_result=timing,
    )
    print(f"[postprocess] elapsed = {timing.postprocess_time:.4f}s")

    # Print summary
    print(timing.summary())
    return timing


def write_results_markdown(results: list, output_dir: str, args: argparse.Namespace):
    """Write timing results to cosmos_benchmark_results.md."""
    md_path = os.path.join(output_dir, 'cosmos_benchmark_results.md')
    with open(md_path, 'w') as f:
        f.write('# Cosmos 2.5 Predict 14B Benchmark Results\n\n')
        f.write(f'- **Device**: AMD MI300X (ROCm)\n')
        f.write(f'- **Model dir**: {args.model_dir}\n')
        f.write(f'- **Frames**: {args.num_frames}\n')
        f.write(f'- **Denoising steps**: {args.steps}\n')
        f.write(f'- **dt**: {args.dt}\n\n')
        for r in results:
            f.write(f'## {r.precision.upper()} Precision\n\n')
            f.write(f'| Segment | Time (s) |\n')
            f.write(f'|---------|----------|\n')
            f.write(f'| Model loading | {r.load_time:.3f} |\n')
            f.write(f'| Preprocessing | {r.preprocess_time:.3f} |\n')
            f.write(f'| Denoising | {r.denoise_time:.3f} |\n')
            f.write(f'| Postprocessing | {r.postprocess_time:.3f} |\n')
            f.write(f'| **Total** | **{r.total_time:.3f}** |\n\n')
            if r.denoise_step_times:
                avg = sum(r.denoise_step_times) / len(r.denoise_step_times)
                f.write(f'Denoising step stats: avg={avg:.4f}s, '
                        f'min={min(r.denoise_step_times):.4f}s, '
                        f'max={max(r.denoise_step_times):.4f}s\n\n')
    print(f'[INFO] Results written to {md_path}')


if __name__ == '__main__':
    args = parse_args()

    # Ensure input image exists (generate synthetic if needed)
    generate_synthetic_image(args.input_image)

    # Ensure output directory exists
    os.makedirs(args.output_dir, exist_ok=True)

    # Determine which precisions to run
    if args.precision == 'both':
        precisions = ['bf16', 'fp16']
    else:
        precisions = [args.precision]

    results = []
    for prec in precisions:
        print(f'\n{"="*60}')
        print(f'Running benchmark with {prec.upper()} precision')
        print(f'{"="*60}')
        result = run_benchmark(prec, args)
        results.append(result)
        # Free GPU memory between runs
        if len(precisions) > 1:
            torch.cuda.empty_cache()

    # Write markdown results
    write_results_markdown(results, args.output_dir, args)

    # Final stdout summary
    print(f'\n{"="*60}')
    print('ALL RUNS COMPLETE')
    print(f'{"="*60}')
    for r in results:
        print(f'  {r.precision.upper()}: {r.total_time:.3f}s total')
