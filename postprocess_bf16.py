#!/usr/bin/env python3
"""postprocess_bf16.py — BF16 video postprocessing stage for Cosmos 2.5 Predict 14B.

Loads a denoised tensor, converts frames to uint8, and writes a video file.
"""

# HIP/ROCm compatibility shims (must precede torch import)
import hip_compat  # noqa: F401

import argparse
import json
import time

import torch
import torchvision

PRECISION_MAP = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}

# ── Argument parsing ─────────────────────────────────────────────────────
ap = argparse.ArgumentParser(description="BF16 video postprocessing.",
                             formatter_class=argparse.ArgumentDefaultsHelpFormatter)
ap.add_argument("--input", default="denoised_bf16.pt", help="Path to denoised tensor (.pt).")
ap.add_argument("--output", default="output_bf16.mp4", help="Path to output video.")
ap.add_argument("--fps", type=int, default=8, help="Frames per second for output video.")
ap.add_argument("--expected-frames", type=int, default=24, help="Expected frame count.")
ap.add_argument("--precision", default="bf16", choices=sorted(PRECISION_MAP),
                help="Floating-point precision for tensor loading.")
ap.add_argument("--timing-output", default="postprocess_bf16_timing.json",
                help="Path to save per-stage timing JSON.")
args = ap.parse_args()

DTYPE = PRECISION_MAP[args.precision]

# ── Load denoised tensor ─────────────────────────────────────────────────
print(f"[INFO] Loading denoised tensor from: {args.input}")
denoised = torch.load(args.input, map_location="cuda", weights_only=True).to(dtype=DTYPE)

# ── Postprocessing ───────────────────────────────────────────────────────
print("[INFO] Starting video postprocessing")

torch.cuda.synchronize()
_t0 = time.perf_counter()

# Normalise layout: drop batch dim → (C, T, H, W) or (T, C, H, W)
frames_raw = denoised.squeeze(0)
if frames_raw.ndim == 4 and frames_raw.shape[0] != args.expected_frames:
    # (C, T, H, W) → (T, C, H, W)
    frames_raw = frames_raw.permute(1, 0, 2, 3)

# (T, C, H, W) → (T, H, W, C), clamp [-1,1] → [0,255] uint8
frames_uint8 = (
    frames_raw.permute(0, 2, 3, 1)
    .float()
    .clamp(-1.0, 1.0)
    .add(1.0)
    .mul(127.5)
    .to(torch.uint8)
    .cpu()
)

assert frames_uint8.shape[0] == args.expected_frames, (
    f"Expected {args.expected_frames} frames, got {frames_uint8.shape[0]}"
)

# Write video — torchvision expects (T, H, W, C) uint8
torchvision.io.write_video(args.output, frames_uint8, fps=args.fps)

torch.cuda.synchronize()
elapsed = time.perf_counter() - _t0

print(f"[INFO] Video written ({args.expected_frames} frames) in {elapsed:.3f}s")

# ── Save timing ──────────────────────────────────────────────────────────
with open(args.timing_output, "w") as fh:
    json.dump({"postprocess_s": elapsed}, fh)

print(f"[INFO] BF16 postprocessing complete. Output: {args.output}")
