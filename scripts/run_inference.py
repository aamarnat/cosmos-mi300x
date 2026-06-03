#!/usr/bin/env python3
"""
run_inference.py
================
Benchmark script for Cosmos 2.5 Predict (image-to-video) inference on
AMD Instinct MI300X (ROCm/HIP) via the Diffusers pipeline API.

The Diffusers path is chosen deliberately to bypass transformer_engine and
any CUDA-kernel–level calls that are not yet ported to ROCm; every GPU
operation goes through PyTorch's HIP backend instead.

Usage
-----
    python scripts/run_inference.py \\
        --model-id /workspace/weights/cosmos-predict2-5 \\
        --input-image /workspace/input/input_ball_on_table.png \\
        --output-dir /workspace/output \\
        --num-frames 24 \\
        --num-inference-steps 35 \\
        --precision both

Required packages (exact pins for reproducibility)
---------------------------------------------------
    torch          == 2.10.0  (ROCm 7.2.4 build for AMD MI300X; see Dockerfile)
    diffusers      — Requires diffusers installed from source at commit 441b89740d91922737008a61e7f71407d47944e7
                     pip install git+https://github.com/huggingface/diffusers.git@441b89740d91922737008a61e7f71407d47944e7
    Pillow         == 10.4.0
    imageio        == 2.36.1
    imageio-ffmpeg == 0.5.1   (libav backend used by imageio for MP4 write)
    numpy          == 1.26.4
    transformers   == 4.51.3
    accelerate     == 1.6.0

See requirements.txt in the repo root for pip-installable pins.
"""

# =============================================================================
# Standard library
# =============================================================================
import argparse
import json
import os
import sys
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Dict, Any

# =============================================================================
# Third-party: torch
# CUDA-to-HIP: PyTorch compiled with ROCm exposes AMD GPUs under the "cuda"
# device namespace via HIP.  Every torch.cuda.* call below transparently maps
# to the equivalent HIP runtime call on ROCm builds.
# =============================================================================
import torch

# =============================================================================
# Third-party: PIL / imageio / numpy
# =============================================================================
import numpy as np
from PIL import Image

# imageio + imageio-ffmpeg provide cross-platform MP4 write without opencv.
import imageio

# =============================================================================
# Robust Cosmos pipeline import with multi-alias fallback
# ROCm-safe: Diffusers pipeline bypasses transformer_engine entirely
# =============================================================================
try:
    from diffusers import Cosmos2_5_PredictBasePipeline as CosmosPipeline  # type: ignore
except ImportError:
    try:
        from diffusers import CosmosPredict25Pipeline as CosmosPipeline  # type: ignore
    except ImportError:
        try:
            from diffusers import Cosmos25PredictPipeline as CosmosPipeline  # type: ignore
        except ImportError:
            import diffusers as _diffusers_mod
            cosmos_names = [
                n for n in dir(_diffusers_mod) if "cosmos" in n.lower() or "Cosmos" in n
            ]
            raise ImportError(
                f"Cannot find Cosmos pipeline class in diffusers "
                f"{_diffusers_mod.__version__}. "
                f"Available Cosmos-related names: {cosmos_names}"
            )


# =============================================================================
# Helpers
# =============================================================================

def gpu_sync_time() -> float:
    """
    Return a wall-clock timestamp that is guaranteed to be *after* all
    pending GPU work has completed.

    CUDA-to-HIP: torch.cuda.synchronize() issues a hipDeviceSynchronize()
    on ROCm builds, ensuring the HIP command queue is fully drained before
    we snapshot the timer.  The call is a no-op when no GPU is available,
    so it is safe to call on CPU-only machines for testing.
    """
    if torch.cuda.is_available():
        # CUDA-to-HIP: hipDeviceSynchronize() under the hood on ROCm
        torch.cuda.synchronize()
    return time.perf_counter()


@contextmanager
def timed_phase(label: str):
    """Context manager that prints a phase header / footer with elapsed time."""
    print(f"\n{'='*60}")
    print(f"  Phase: {label}")
    print(f"{'='*60}")
    t0 = gpu_sync_time()
    yield
    elapsed = gpu_sync_time() - t0
    print(f"  ✓ {label} completed in {elapsed:.3f}s")


def validate_rocm_hip_env() -> None:
    """
    Validate that the ROCm/HIP environment is functional before running any
    CUDA-mapped operations.  On ROCm builds, torch.cuda.* calls translate to
    HIP; this function ensures the translation layer is working and at least
    one GPU is visible.

    CUDA-to-HIP: This validation is critical because CUDA kernel binaries
    (PTX / cubin) are NOT compatible with ROCm.  We confirm PyTorch's HIP
    backend is active so that all subsequent torch.cuda.* calls route through
    hipDeviceSynchronize, hipMalloc, etc. rather than attempting to load CUDA
    kernels.
    """
    if not torch.cuda.is_available():
        print(
            "WARNING: torch.cuda.is_available() returned False.\n"
            "  On ROCm builds this means the HIP runtime cannot see any GPUs.\n"
            "  Check that /dev/kfd and /dev/dri are accessible and that\n"
            "  HIP_VISIBLE_DEVICES or ROCR_VISIBLE_DEVICES is set correctly."
        )
        return

    # CUDA-to-HIP: torch.version.hip is set on ROCm builds; torch.version.cuda
    # is set on NVIDIA builds.  Both are valid — we just log which backend is
    # active so the user knows which code path is taken.
    hip_version = getattr(torch.version, "hip", None)
    cuda_version = getattr(torch.version, "cuda", None)
    if hip_version:
        print(f"  ROCm/HIP backend detected: HIP {hip_version}")
    elif cuda_version:
        print(f"  NVIDIA/CUDA backend detected: CUDA {cuda_version}")
    else:
        print("  WARNING: Neither HIP nor CUDA version string found in torch.version")

    # Smoke-test: allocate a tiny tensor on device 0 to confirm the runtime
    # is functional.  This catches misconfigured HSA_OVERRIDE_GFX_VERSION or
    # missing ROCm driver issues early with a clear error message.
    try:
        _smoke = torch.zeros(1, device="cuda")  # CUDA-to-HIP: hipMalloc
        del _smoke
    except RuntimeError as exc:
        print(
            f"  FATAL: Cannot allocate on GPU 0.  ROCm/HIP runtime error:\n"
            f"    {exc}\n"
            f"  Ensure HSA_OVERRIDE_GFX_VERSION and HIP_VISIBLE_DEVICES are correct."
        )
        sys.exit(1)


def print_device_info() -> None:
    """Print relevant GPU / ROCm / CUDA environment information."""
    print("\n--- Device Information ---")

    # CUDA-to-HIP: torch.cuda.is_available() returns True on ROCm builds when
    # AMD GPUs are accessible via the HIP runtime.
    if not torch.cuda.is_available():
        print("  WARNING: No CUDA/HIP-capable device found.  Inference will run on CPU.")
        return

    # ROCm exposes AMD GPUs as "cuda" devices in PyTorch; report whichever
    # HIP_VISIBLE_DEVICES / ROCR_VISIBLE_DEVICES env var is set so the caller
    # knows which physical devices are in scope.
    #
    # CUDA-to-HIP: On ROCm, CUDA_VISIBLE_DEVICES is still respected because
    # PyTorch's HIP translation layer maps it internally.  However,
    # HIP_VISIBLE_DEVICES and ROCR_VISIBLE_DEVICES are the *native* ROCm env
    # vars and take precedence when set.  We report all three so the user can
    # diagnose device visibility issues regardless of which var they set.
    hip_visible  = os.environ.get("HIP_VISIBLE_DEVICES", "<not set>")
    rocr_visible = os.environ.get("ROCR_VISIBLE_DEVICES", "<not set>")
    cuda_visible = os.environ.get("CUDA_VISIBLE_DEVICES", "<not set>")

    print(f"  HIP_VISIBLE_DEVICES  : {hip_visible}")
    print(f"  ROCR_VISIBLE_DEVICES : {rocr_visible}")
    print(f"  CUDA_VISIBLE_DEVICES : {cuda_visible}")

    device_count = torch.cuda.device_count()  # CUDA-to-HIP: hipGetDeviceCount()
    print(f"  Visible GPU count    : {device_count}")

    for i in range(device_count):
        name  = torch.cuda.get_device_name(i)          # CUDA-to-HIP: hipGetDeviceProperties
        props = torch.cuda.get_device_properties(i)    # CUDA-to-HIP: hipGetDeviceProperties
        total_gb = props.total_memory / (1024 ** 3)
        print(f"  GPU {i}: {name}  ({total_gb:.1f} GiB total)")

    print(f"  PyTorch version      : {torch.__version__}")
    print(f"  torch.version.hip    : {getattr(torch.version, 'hip', 'N/A')}")
    print(f"  torch.version.cuda   : {getattr(torch.version, 'cuda', 'N/A')}")
    print()


def frames_to_numpy(frames) -> np.ndarray:
    """
    Convert a list of frames (PIL Images *or* torch.Tensors) to a NumPy
    uint8 array of shape (T, H, W, 3) suitable for imageio.

    Cosmos pipelines may return either PIL Images or float tensors in
    [0, 1] depending on the diffusers version, so we handle both.
    """
    converted = []
    for frame in frames:
        if isinstance(frame, Image.Image):
            converted.append(np.array(frame.convert("RGB"), dtype=np.uint8))
        elif isinstance(frame, torch.Tensor):
            # CUDA-to-HIP: .cpu() issues a hipMemcpy D→H on ROCm builds
            t = frame.cpu()
            if t.ndim == 3 and t.shape[0] in (1, 3, 4):
                # (C, H, W) → (H, W, C)
                t = t.permute(1, 2, 0)
            arr = t.float().numpy()
            if arr.max() <= 1.0:
                arr = (arr * 255).clip(0, 255)
            converted.append(arr.astype(np.uint8)[..., :3])
        else:
            raise TypeError(f"Unexpected frame type: {type(frame)}")
    return np.stack(converted, axis=0)  # (T, H, W, 3)


def save_video(frames_np: np.ndarray, output_path: str, fps: int = 24) -> None:
    """
    Write a uint8 (T, H, W, 3) NumPy array to an MP4 file using imageio.

    imageio-ffmpeg is used as the backend for MP4 encoding; it must be
    installed separately (`pip install imageio-ffmpeg`).
    """
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    writer = imageio.get_writer(str(out), fps=fps, codec="libx264", quality=8)
    for frame in frames_np:
        writer.append_data(frame)
    writer.close()
    print(f"  Video saved → {out}  ({len(frames_np)} frames @ {fps} fps)")


# =============================================================================
# Core benchmark function
# =============================================================================

def run_inference_for_precision(
    *,
    model_id: str,
    input_image: Image.Image,
    precision: str,
    num_frames: int,
    num_inference_steps: int,
    output_dir: str,
    guidance_scale: float = 7.0,
    fps: int = 24,
    seed: int = 42,
) -> Dict[str, Any]:
    """
    Load the Cosmos 2.5 pipeline, run image-to-video inference for a single
    precision mode, and return a dict of per-phase timings (in seconds).

    Parameters
    ----------
    model_id            : HuggingFace model ID or local path to weights.
    input_image         : Pre-loaded PIL Image (conditioning frame).
    precision           : "fp16" or "bf16".
    num_frames          : Number of video frames to generate.
    num_inference_steps : DDIM/DDPM denoising steps.
    output_dir          : Directory where the output MP4 is written.
    guidance_scale      : Classifier-free guidance scale.
    fps                 : Frames-per-second for the output video.
    seed                : RNG seed for the torch Generator.

    Returns
    -------
    dict with keys: precision, load_s, preprocess_s, denoise_s,
                    postprocess_s, total_s  (all floats, seconds)
    On OOM: same keys but all timing values are -1 and "error" == "OOM".
    """

    dtype_map = {
        "fp16": torch.float16,
        "bf16": torch.bfloat16,
    }
    torch_dtype = dtype_map[precision]

    # Output filename encodes precision + frame count for easy identification
    video_filename = f"cosmos_{precision}_ball_{num_frames}frames.mp4"
    video_path = os.path.join(output_dir, video_filename)
    os.makedirs(output_dir, exist_ok=True)

    pipe = None  # keep reference so we can del on OOM path

    try:
        # ------------------------------------------------------------------
        # Phase 1 — Model Loading
        # Includes: CosmosPipeline import resolution (already done above),
        #           from_pretrained() weight download / deserialization,
        #           and .to("cuda") host→device weight transfer.
        # ------------------------------------------------------------------
        with timed_phase(f"[{precision}] Phase 1: Model Loading"):
            t_load_start = gpu_sync_time()

            # from_pretrained downloads or reads weights from local cache.
            # CUDA-to-HIP: weights are loaded to CPU first, then transferred
            # to the AMD GPU via hipMemcpy in the .to("cuda") call below.
            pipe = CosmosPipeline.from_pretrained(
                model_id,
                torch_dtype=torch_dtype,
                # low_cpu_mem_usage reduces peak RAM during deserialization
                low_cpu_mem_usage=True,
            )

            # CUDA-to-HIP: .to("cuda") resolves to device 0 of the HIP
            # runtime; use HIP_VISIBLE_DEVICES to restrict which physical
            # GPU is targeted.
            pipe = pipe.to("cuda")  # CUDA-to-HIP: hipMemcpy H→D for all params

            # Optional memory optimisation: offload attention KV to CPU when
            # VRAM is tight.  Comment out if latency matters more than memory.
            # pipe.enable_attention_slicing()

            t_load_end = gpu_sync_time()

        load_s = t_load_end - t_load_start

        # ------------------------------------------------------------------
        # Phase 2 — Preprocessing
        # The input image is already loaded outside this function; we time
        # only the RNG generator setup (and any pipeline pre-processing that
        # occurs before the denoising loop).
        # ------------------------------------------------------------------
        with timed_phase(f"[{precision}] Phase 2: Preprocessing"):
            t_pre_start = gpu_sync_time()

            # CUDA-to-HIP: torch.Generator("cuda") creates a HIP-side RNG
            # state on ROCm builds.  Seeding ensures reproducible noise.
            generator = torch.Generator("cuda").manual_seed(seed)  # CUDA-to-HIP: hiprandCreateGenerator

            t_pre_end = gpu_sync_time()

        preprocess_s = t_pre_end - t_pre_start

        # ------------------------------------------------------------------
        # Phase 3 — Denoising (the main inference / forward-pass loop)
        # The pipeline's __call__ runs the full DDIM/DDPM schedule.
        # CUDA-to-HIP: all tensor operations inside pipe() execute on the
        # AMD GPU via HIP kernels; no CUDA PTX / cubin is loaded.
        # ------------------------------------------------------------------
        with timed_phase(f"[{precision}] Phase 3: Denoising ({num_inference_steps} steps)"):
            t_denoise_start = gpu_sync_time()

            output = pipe(
                image=input_image,
                num_frames=num_frames,
                num_inference_steps=num_inference_steps,
                guidance_scale=guidance_scale,
                generator=generator,
            )

            t_denoise_end = gpu_sync_time()  # synchronize ensures GPU work is done

        denoise_s = t_denoise_end - t_denoise_start

        # ------------------------------------------------------------------
        # Phase 4 — Postprocessing
        # Extract frames from pipeline output, convert to uint8, save MP4.
        # CUDA-to-HIP: frames returned as tensors require .cpu() (hipMemcpy
        # D→H) before numpy conversion; PIL frames are already on host.
        # ------------------------------------------------------------------
        with timed_phase(f"[{precision}] Phase 4: Postprocessing"):
            t_post_start = gpu_sync_time()

            # output.frames is typically a list of lists: output.frames[0]
            # holds the frames for the first batch item.
            raw_frames = output.frames[0]

            frames_np = frames_to_numpy(raw_frames)  # (T, H, W, 3) uint8
            save_video(frames_np, video_path, fps=fps)

            t_post_end = gpu_sync_time()

        postprocess_s = t_post_end - t_post_start
        total_s = load_s + preprocess_s + denoise_s + postprocess_s

        timings: Dict[str, Any] = {
            "precision":      precision,
            "load_s":         round(load_s, 4),
            "preprocess_s":   round(preprocess_s, 4),
            "denoise_s":      round(denoise_s, 4),
            "postprocess_s":  round(postprocess_s, 4),
            "total_s":        round(total_s, 4),
            "num_frames":     num_frames,
            "num_inference_steps": num_inference_steps,
            "output_video":   video_path,
        }

        print(f"\n  Timing summary ({precision}):")
        for k, v in timings.items():
            print(f"    {k:25s}: {v}")

        return timings

    # ------------------------------------------------------------------
    # OOM handling — catches both torch.cuda.OutOfMemoryError (PyTorch ≥ 1.9)
    # and older RuntimeError("CUDA out of memory …") / HIP equivalents.
    # CUDA-to-HIP: hipErrorOutOfMemory surfaces as RuntimeError on some ROCm
    # versions; the "out of memory" substring check catches both forms.
    # ------------------------------------------------------------------
    except torch.cuda.OutOfMemoryError as exc:
        _handle_oom(exc, precision, num_frames, num_inference_steps)
        return _oom_timings(precision)

    except RuntimeError as exc:
        if "out of memory" in str(exc).lower():
            _handle_oom(exc, precision, num_frames, num_inference_steps)
            return _oom_timings(precision)
        raise

    finally:
        # Always release pipeline weights back to the allocator so that
        # subsequent precision runs (or the caller) can reclaim VRAM.
        if pipe is not None:
            del pipe
            # CUDA-to-HIP: hipFree via torch's caching allocator
            torch.cuda.empty_cache()  # CUDA-to-HIP: hipFree for cached blocks


def _handle_oom(
    exc: Exception,
    precision: str,
    num_frames: int,
    num_inference_steps: int,
) -> None:
    """Print a human-friendly OOM diagnostic and GPU memory summary."""
    print(
        f"\n{'!'*60}\n"
        f"  OUT-OF-MEMORY during {precision} inference!\n"
        f"  Current precision    : {precision}\n"
        f"  Requested frames     : {num_frames}  "
        f"→ try fewer with --num-frames\n"
        f"  Inference steps      : {num_inference_steps}  "
        f"→ try fewer with --num-inference-steps\n"
        f"  Exception            : {exc}\n"
        f"{'!'*60}"
    )
    if torch.cuda.is_available():
        # CUDA-to-HIP: torch.cuda.memory_summary() queries hipGetMemInfo
        # and the PyTorch caching allocator statistics.
        print("\n  GPU memory summary:\n")
        print(torch.cuda.memory_summary())  # CUDA-to-HIP: hipGetMemInfo


def _oom_timings(precision: str) -> Dict[str, Any]:
    """Return a sentinel timings dict indicating an OOM failure."""
    return {
        "precision":           precision,
        "load_s":              -1,
        "preprocess_s":        -1,
        "denoise_s":           -1,
        "postprocess_s":       -1,
        "total_s":             -1,
        "error":               "OOM",
    }


# =============================================================================
# CLI
# =============================================================================

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Cosmos 2.5 image-to-video benchmark — ROCm/HIP + CUDA compatible.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument(
        "--model-id",
        default="/workspace/weights/cosmos-predict2-5",
        help="HuggingFace model ID or local path to Cosmos 2.5 Predict weights.",
    )
    p.add_argument(
        "--input-image",
        default="/workspace/input/input_ball_on_table.png",
        help="Path to the conditioning input image (PNG/JPEG).",
    )
    p.add_argument(
        "--output-dir",
        default="/workspace/output",
        help="Directory where output MP4(s) and timings.json are written.",
    )
    p.add_argument(
        "--num-frames",
        type=int,
        default=24,
        help="Number of video frames to generate.",
    )
    p.add_argument(
        "--num-inference-steps",
        type=int,
        default=35,
        help="Number of denoising steps.",
    )
    p.add_argument(
        "--precision",
        choices=["fp16", "bf16", "both"],
        default="both",
        help=(
            "Floating-point precision for model weights and activations. "
            "'both' runs FP16 then BF16 sequentially, freeing VRAM between runs."
        ),
    )
    p.add_argument(
        "--guidance-scale",
        type=float,
        default=7.0,
        help="Classifier-free guidance scale.",
    )
    p.add_argument(
        "--fps",
        type=int,
        default=24,
        help="Frames per second for the output MP4.",
    )
    p.add_argument(
        "--seed",
        type=int,
        default=42,
        help="RNG seed for reproducible noise generation.",
    )
    return p.parse_args()


def main() -> None:
    args = parse_args()

    # -------------------------------------------------------------------------
    # ROCm/HIP validation — confirm GPU runtime is functional before any
    # CUDA-mapped operations.  This prevents cryptic errors from missing
    # drivers or misconfigured env vars.
    # CUDA-to-HIP: must validate HIP backend before torch.cuda.* calls
    # -------------------------------------------------------------------------
    validate_rocm_hip_env()

    # -------------------------------------------------------------------------
    # Environment / device diagnostics
    # -------------------------------------------------------------------------
    print_device_info()

    # -------------------------------------------------------------------------
    # Load input image once; both precision runs share the same conditioning
    # frame.  PIL keeps it on CPU — no GPU transfer needed here.
    # -------------------------------------------------------------------------
    print(f"Loading input image: {args.input_image}")
    input_image = Image.open(args.input_image).convert("RGB")
    print(f"  Size: {input_image.size}  Mode: {input_image.mode}")

    # -------------------------------------------------------------------------
    # Determine which precision modes to run
    # -------------------------------------------------------------------------
    if args.precision == "both":
        precision_modes = ["fp16", "bf16"]
    else:
        precision_modes = [args.precision]

    all_timings = []

    for prec in precision_modes:
        print(f"\n{'#'*60}")
        print(f"  Starting {prec.upper()} inference run")
        print(f"{'#'*60}")

        timings = run_inference_for_precision(
            model_id=args.model_id,
            input_image=input_image,
            precision=prec,
            num_frames=args.num_frames,
            num_inference_steps=args.num_inference_steps,
            output_dir=args.output_dir,
            guidance_scale=args.guidance_scale,
            fps=args.fps,
            seed=args.seed,
        )
        all_timings.append(timings)

        # When running both precisions, explicitly empty the VRAM cache
        # between runs so the next pipeline has the full VRAM budget.
        # CUDA-to-HIP: hipFree via torch's block-level caching allocator
        if args.precision == "both" and prec != precision_modes[-1]:
            print("\n  Clearing GPU cache before next precision run …")
            torch.cuda.empty_cache()  # CUDA-to-HIP: hipFree cached blocks

    # -------------------------------------------------------------------------
    # Save timings.json
    # -------------------------------------------------------------------------
    os.makedirs(args.output_dir, exist_ok=True)
    timings_path = os.path.join(args.output_dir, "timings.json")
    with open(timings_path, "w", encoding="utf-8") as fh:
        json.dump(all_timings, fh, indent=2)
    print(f"\nTimings written → {timings_path}")

    # -------------------------------------------------------------------------
    # Final summary table
    # -------------------------------------------------------------------------
    print(f"\n{'='*60}")
    print("  FINAL BENCHMARK SUMMARY")
    print(f"{'='*60}")
    header = f"  {'precision':>10}  {'load':>8}  {'preprocess':>10}  {'denoise':>9}  {'postproc':>9}  {'total':>8}  {'status':>6}"
    print(header)
    print(f"  {'-'*len(header.strip())}")
    for t in all_timings:
        err = t.get("error", "OK")
        print(
            f"  {t['precision']:>10}  "
            f"{t['load_s']:>8.3f}  "
            f"{t['preprocess_s']:>10.3f}  "
            f"{t['denoise_s']:>9.3f}  "
            f"{t['postprocess_s']:>9.3f}  "
            f"{t['total_s']:>8.3f}  "
            f"{err:>6}"
        )
    print(f"{'='*60}\n")


if __name__ == "__main__":
    main()
