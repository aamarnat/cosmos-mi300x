#!/usr/bin/env python3
"""FP16/BF16 inference scaffold with timing utilities."""
import cosmos_hip_compat
cosmos_hip_compat.apply_all_patches()
import os
import sys
import json
import time
import argparse
import torch
import torchvision.transforms.functional as TF
import imageio
from PIL import Image


class SyncTimer:
    """Context manager that records GPU-synchronised wall-clock time."""

    def __init__(self, timings_dict, key_name):
        self._timings = timings_dict
        self._key = key_name
        self._start = None

    def __enter__(self):
        torch.cuda.synchronize()
        self._start = time.perf_counter()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        torch.cuda.synchronize()
        end = time.perf_counter()
        self._timings[self._key] = end - self._start
        return False


def build_parser():
    """Return an ArgumentParser for inference options."""
    parser = argparse.ArgumentParser(description="Run inference (FP16/BF16)")
    parser.add_argument("--precision", choices=["fp16", "bf16"], default="fp16")
    parser.add_argument("--input", default="test_input.png")
    parser.add_argument("--output", default="output_fp16.mp4")
    parser.add_argument(
        "--checkpoint-dir",
        default=os.environ.get("COSMOS_CHECKPOINT_DIR", "./checkpoints"),
    )
    return parser


DTYPE_MAP = {"fp16": torch.float16, "bf16": torch.bfloat16}
timings = {}


def main(args, dtype, timings):
    """Run FP16/BF16 Cosmos inference: load model, preprocess, infer, save."""

    from cosmos1.models.autoregressive.inference.world_generation_pipeline import (
        ARBaseGenerationPipeline,
    )

    # ── MODEL LOADING ─────────────────────────────────────────────────────────
    with SyncTimer(timings, "t_load"):
        checkpoint_dir = os.path.abspath(args.checkpoint_dir)

        # Cosmos-1.0-Autoregressive-13B contains "13B" in its path; the
        # pipeline's detect_model_size_from_ckpt_path maps that to "13b" which
        # resolves to the 12b base architecture with cross-attention heads for
        # the full 14 B parameter count.
        checkpoint_name = "Cosmos-1.0-Autoregressive-13B"

        # Override torch default dtype *before* weight allocation so that
        # the pipeline allocates tensors in the requested precision
        # (the config hard-codes "bfloat16"; we shadow it here).
        torch.set_default_dtype(dtype)

        pipeline = ARBaseGenerationPipeline(
            inference_type="base",
            checkpoint_dir=checkpoint_dir,
            checkpoint_name=checkpoint_name,
            disable_diffusion_decoder=True,   # skip decoder for timing focus
            offload_guardrail_models=True,
            offload_diffusion_decoder=True,
            offload_network=False,
            offload_tokenizer=False,
        )

        # Restore default dtype after construction
        torch.set_default_dtype(torch.float32)

        # Cast the AR model to the requested dtype and lock to cuda:0
        pipeline.model.model.to(device="cuda:0", dtype=dtype)
        pipeline.model.model.eval()

    # All subsequent phases run without gradient tracking.
    with torch.no_grad():
        # ── PREPROCESSING PHASE ───────────────────────────────────────────────
        with SyncTimer(timings, "t_pre"):
            # Determine expected spatial resolution from model config if present,
            # else fall back to the Cosmos 2.5 Predict default of 1024×576 (W×H).
            cfg = getattr(pipeline, "config", None)
            img_w = getattr(cfg, "image_width",  1024)
            img_h = getattr(cfg, "image_height",  576)

            # Load and resize/centre-crop the conditioning image.
            pil_img = Image.open(args.input).convert("RGB")
            scale = max(img_w / pil_img.width, img_h / pil_img.height)
            new_w = round(pil_img.width  * scale)
            new_h = round(pil_img.height * scale)
            pil_img = pil_img.resize((new_w, new_h), Image.LANCZOS)
            left = (new_w - img_w) // 2
            top  = (new_h - img_h) // 2
            pil_img = pil_img.crop((left, top, left + img_w, top + img_h))

            # Convert to float tensor in [-1, 1], shape (1, 3, H, W).
            # Derive the device from the already-loaded model so the script
            # works correctly on multi-GPU hosts and CPU-only environments.
            model_device = next(pipeline.model.model.parameters()).device
            pixel_tensor = TF.to_tensor(pil_img)          # [3, H, W] in [0, 1]
            pixel_tensor = pixel_tensor * 2.0 - 1.0       # rescale to [-1, 1]
            pixel_tensor = pixel_tensor.unsqueeze(0).to(device=model_device, dtype=dtype)

            # Generation conditioning config: 24 frames @ 5 fps → 4.8 s clip.
            # Stored on pipeline so subsequent phases can access it without
            # relying on this closure's local scope.
            pipeline.gen_cfg = {"num_frames": 24, "fps": 5, "dt": 0.2}

        # ── DENOISING / GENERATION PHASE ──────────────────────────────────────
        with SyncTimer(timings, "t_denoise"):
            num_frames = pipeline.gen_cfg["num_frames"]   # 24
            fps        = pipeline.gen_cfg["fps"]           # 5  →  dt = 0.2 s

            # Cosmos AR pipelines expose a `generate` method that accepts a
            # conditioning pixel tensor and returns the raw output (latents or
            # decoded pixel tensor depending on whether the diffusion decoder is
            # enabled).  We pass the standard generation kwargs that control the
            # temporal extent of the clip.
            generate_fn = getattr(pipeline, "generate", None)
            if generate_fn is not None:
                raw_output = generate_fn(
                    conditioning_image=pixel_tensor,   # (1, 3, H, W) in [-1, 1]
                    num_frames=num_frames,
                    fps=fps,
                )
            else:
                # Fallback: run the AR model's sampling loop directly and
                # collect the resulting token sequence as the raw output.
                raw_output = pipeline.model.model.generate(
                    pixel_tensor,
                    num_video_frames=num_frames,
                )

        # ── SAVE VIDEO ARTIFACT ───────────────────────────────────────────────
        # Normalise raw_output to uint8 frames and write to disk as mp4.
        vid = raw_output.float().clamp(-1, 1)           # (1, C, T, H, W) or (1, T, C, H, W)
        if vid.ndim == 5 and vid.shape[1] == 3:         # (1, C, T, H, W) → (T, H, W, C)
            vid = vid[0].permute(1, 2, 3, 0)
        elif vid.ndim == 5:                             # (1, T, C, H, W) → (T, H, W, C)
            vid = vid[0].permute(0, 2, 3, 1)
        else:                                           # (T, C, H, W) → (T, H, W, C)
            vid = vid.permute(0, 2, 3, 1)
        frames = ((vid * 0.5 + 0.5) * 255).to(torch.uint8).cpu().numpy()
        imageio.mimwrite(args.output, frames, fps=pipeline.gen_cfg["fps"])
        print(f"Video saved to {args.output} ({frames.shape[0]} frames)")


def _save_timings(timings, path="timings.json"):
    """Persist collected timings to disk (called even on partial runs)."""
    with open(path, "w") as fh:
        json.dump(timings, fh, indent=2)
    print(f"Timings written to {path}")


if __name__ == "__main__":
    parser = build_parser()
    args = parser.parse_args()
    dtype = DTYPE_MAP[args.precision]
    try:
        main(args, dtype, timings)
    finally:
        _save_timings(timings)
