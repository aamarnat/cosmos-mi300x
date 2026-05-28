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
    dtype: torch.dtype,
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
        dtype:      Expected to be ``torch.bfloat16``; the cast inside this
                    function is always ``torch.bfloat16`` regardless.
        timings:    Mutable dict that will receive the ``"t_pre"`` entry.
        img_w:      Target frame width in pixels (default 1024).
        img_h:      Target frame height in pixels (default 576).
        device:     Device string for the output tensor (default ``"cuda:0"``).

    Returns:
        A ``(1, 3, img_h, img_w)`` tensor on *device* with dtype
        ``torch.bfloat16`` and values in ``[-1, 1]``.
    """
    import numpy as np  # noqa: F401 – kept here for symmetry with fp16 script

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
    dtype: torch.dtype,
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
        dtype:      Expected to be ``torch.bfloat16``; the autocast context
                    inside this function always uses ``torch.bfloat16``.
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
