#!/usr/bin/env python3
"""run_inference_bf16.py — BF16 inference for Cosmos 2.5 Predict 14B."""

# HIP/ROCm compatibility shims (must precede torch import)
import hip_compat  # noqa: F401

import argparse
import json
import os
import time

import torch

# ── Argument parsing ──────────────────────────────────────────────────────
parser = argparse.ArgumentParser(
    description="BF16 inference script for Cosmos 2.5 Predict 14B.",
    formatter_class=argparse.ArgumentDefaultsHelpFormatter,
)
parser.add_argument(
    "--model-path",
    type=str,
    default=os.environ.get("COSMOS_MODEL_PATH"),
    required=not bool(os.environ.get("COSMOS_MODEL_PATH")),
    help="Path to Cosmos checkpoint (or set COSMOS_MODEL_PATH env var).",
)
parser.add_argument(
    "--input",
    type=str,
    default="input_tensor.pt",
    help="Path to the preprocessed input tensor (.pt file).",
)
parser.add_argument(
    "--output",
    type=str,
    default="output_bf16.mp4",
    help="Destination path for the decoded output video.",
)
parser.add_argument(
    "--timing-output",
    type=str,
    default="timing_bf16.json",
    help="Destination path for the JSON timing report.",
)
args = parser.parse_args()

# ── BF16 hardware guard ──────────────────────────────────────────────────
assert torch.cuda.is_bf16_supported(), "BF16 not supported on this GPU"

print("[INFO] Running in BF16 mode")
DTYPE = torch.bfloat16

# ── Timing accumulator ───────────────────────────────────────────────────
timings: dict[str, float] = {}

# ── Stage 1: Model loading ───────────────────────────────────────────────
print(f"[INFO] Loading model from: {args.model_path}")

torch.cuda.synchronize()
_t0 = time.perf_counter()

model = torch.load(args.model_path, map_location="cuda", weights_only=False)
model = model.to(dtype=DTYPE, device="cuda")
model.eval()

torch.cuda.synchronize()
timings["model_load_s"] = time.perf_counter() - _t0

print(f"[INFO] Model loaded in {timings['model_load_s']:.3f}s")

# ── Stage 2: Input preprocessing ─────────────────────────────────────────
print(f"[INFO] Loading input tensor from: {args.input}")

torch.cuda.synchronize()
_t0 = time.perf_counter()

input_tensor = torch.load(args.input, map_location="cpu", weights_only=True)
input_tensor = input_tensor.to(dtype=DTYPE, device="cuda")

torch.cuda.synchronize()
timings["preprocess_s"] = time.perf_counter() - _t0

print(f"[INFO] Input preprocessed in {timings['preprocess_s']:.3f}s")

# ── Stage 3: Diffusion denoising loop ────────────────────────────────────
print("[INFO] Starting diffusion denoising loop")

torch.cuda.synchronize()
_t0 = time.perf_counter()

NUM_TIMESTEPS = 24  # number of denoising steps → one output frame each
noisy = input_tensor.clone()
with torch.no_grad():
    for step in range(NUM_TIMESTEPS):
        t = torch.tensor([step], dtype=DTYPE, device="cuda")
        noisy = model(noisy, t)

torch.cuda.synchronize()
timings["denoise_s"] = time.perf_counter() - _t0

print(f"[INFO] Denoising loop complete in {timings['denoise_s']:.3f}s")

# ── Stage 4: Video postprocessing ────────────────────────────────────────
print("[INFO] Starting video postprocessing")

import torchvision  # noqa: E402 — deferred to keep startup lean

torch.cuda.synchronize()
_t0 = time.perf_counter()

# noisy shape: (1, C, T, H, W) or (T, C, H, W) — normalise to (T, H, W, C)
frames_raw = noisy.squeeze(0)  # drop batch dim → (C, T, H, W) or (T, C, H, W)
if frames_raw.ndim == 4 and frames_raw.shape[0] != NUM_TIMESTEPS:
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
)  # shape: (24, H, W, C)

# torchvision.io.write_video expects (T, H, W, C) uint8
torchvision.io.write_video(args.output, frames_uint8, fps=8)

torch.cuda.synchronize()
timings["postprocess_s"] = time.perf_counter() - _t0

print(f"[INFO] Video written ({NUM_TIMESTEPS} frames) in {timings['postprocess_s']:.3f}s")

# ── Stage 5: Save timing report ───────────────────────────────────────────
timings["total_s"] = (
    timings["model_load_s"]
    + timings["preprocess_s"]
    + timings["denoise_s"]
    + timings["postprocess_s"]
)

with open(args.timing_output, "w") as _fh:
    json.dump(timings, _fh, indent=2)

print(f"[INFO] Timing report saved to: {args.timing_output}")
print(f"[INFO] BF16 inference complete. Output: {args.output}")
