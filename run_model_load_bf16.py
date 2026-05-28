#!/usr/bin/env python3
"""run_model_load_bf16.py — BF16 model-loading stage for Cosmos 2.5 Predict 14B.

Loads a checkpoint, casts to BF16, moves to CUDA, saves the state-dict to
--output-path, and prints GPU-synced wall-clock timing.
"""

import argparse
import time

import torch

PRECISION_CHOICES = {"bf16": torch.bfloat16}

parser = argparse.ArgumentParser(
    description="Load a Cosmos checkpoint in BF16 and save the model artifact.",
)
parser.add_argument("--model-path", required=True, help="Path to Cosmos checkpoint.")
parser.add_argument("--output-path", required=True, help="Where to save the loaded model state.")
parser.add_argument("--precision", default="bf16", choices=sorted(PRECISION_CHOICES),
                    help="Precision (default: bf16).")
args = parser.parse_args()

DTYPE = PRECISION_CHOICES[args.precision]

print(f"[INFO] Loading model from: {args.model_path}")

torch.cuda.synchronize()
_t0 = time.perf_counter()

model = torch.load(args.model_path, map_location="cpu", weights_only=False)
model = model.to(dtype=DTYPE, device="cuda")
model.eval()

torch.cuda.synchronize()
timings: dict[str, float] = {"model_load_s": time.perf_counter() - _t0}

print(f"[INFO] model_load_s = {timings['model_load_s']:.3f}s")

torch.save(model.state_dict(), args.output_path)
print(f"[INFO] Saved model artifact to {args.output_path}")
