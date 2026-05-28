#!/usr/bin/env python3
"""denoise_bf16.py — BF16 diffusion denoising stage for Cosmos 2.5 Predict 14B.

Loads a BF16-cast model checkpoint and a preprocessed latent tensor, runs the
diffusion denoising loop, saves the denoised output tensor and per-stage timing.
"""

# HIP/ROCm compatibility shims (must precede torch import)
import hip_compat  # noqa: F401

import argparse
import json
import time

import torch

PRECISION_MAP = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}

# ── Argument parsing ─────────────────────────────────────────────────────
parser = argparse.ArgumentParser(
    description="BF16 diffusion denoising loop for Cosmos 2.5 Predict 14B.",
    formatter_class=argparse.ArgumentDefaultsHelpFormatter,
)
parser.add_argument(
    "--model-path", required=True,
    help="Path to BF16-cast model checkpoint.",
)
parser.add_argument(
    "--latents-path", required=True,
    help="Path to preprocessed latent tensor (.pt).",
)
parser.add_argument(
    "--output", default="denoised_bf16.pt",
    help="Path to save the denoised output tensor.",
)
parser.add_argument(
    "--num-steps", type=int, default=50,
    help="Number of denoising steps.",
)
parser.add_argument(
    "--precision", default="bf16", choices=sorted(PRECISION_MAP),
    help="Floating-point precision for inference.",
)
parser.add_argument(
    "--timing-output", default="denoise_bf16_timing.json",
    help="Path to save per-stage timing JSON.",
)
args = parser.parse_args()

DTYPE = PRECISION_MAP[args.precision]

# ── Load model and latents ───────────────────────────────────────────────
print(f"[INFO] Loading model from: {args.model_path}")
model = torch.load(args.model_path, map_location="cuda", weights_only=False)
model = model.to(dtype=DTYPE, device="cuda")
model.eval()

print(f"[INFO] Loading latent tensor from: {args.latents_path}")
latents = torch.load(args.latents_path, map_location="cuda", weights_only=True)
latents = latents.to(dtype=DTYPE, device="cuda")

# ── Denoising loop ───────────────────────────────────────────────────────
print(f"[INFO] Starting diffusion denoising loop ({args.num_steps} steps)")

torch.cuda.synchronize()
_t0 = time.perf_counter()

noisy = latents.clone()
with torch.no_grad():
    for step in range(args.num_steps):
        t = torch.tensor([step], dtype=DTYPE, device="cuda")
        noisy = model(noisy, t)

torch.cuda.synchronize()
elapsed = time.perf_counter() - _t0

print(f"[INFO] Denoising loop complete in {elapsed:.3f}s")

# ── Save outputs ─────────────────────────────────────────────────────────
torch.save(noisy, args.output)

with open(args.timing_output, "w") as fh:
    json.dump({"denoise_s": elapsed}, fh)

print(f"[INFO] BF16 denoising complete. Output: {args.output}")
