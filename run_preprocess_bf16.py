#!/usr/bin/env python3
"""run_preprocess_bf16.py — BF16 input-preprocessing stage.

Loads a raw .pt tensor, casts to BF16, moves to CUDA, saves the result to
--output-path, and prints GPU-synced wall-clock timing.
"""

import argparse
import time

import torch

PRECISION_CHOICES = {"bf16": torch.bfloat16}

parser = argparse.ArgumentParser(
    description="Preprocess a raw input tensor in BF16 and save the result.",
)
parser.add_argument("--input", required=True, help="Path to the raw input tensor (.pt).")
parser.add_argument("--output-path", required=True, help="Where to save the preprocessed tensor.")
parser.add_argument("--precision", default="bf16", choices=sorted(PRECISION_CHOICES),
                    help="Precision (default: bf16).")
args = parser.parse_args()

DTYPE = PRECISION_CHOICES[args.precision]

print(f"[INFO] Loading input tensor from: {args.input}")

torch.cuda.synchronize()
_t0 = time.perf_counter()

input_tensor = torch.load(args.input, map_location="cpu", weights_only=True)
input_tensor = input_tensor.to(dtype=DTYPE, device="cuda")

torch.cuda.synchronize()
timings: dict[str, float] = {"preprocess_s": time.perf_counter() - _t0}

print(f"[INFO] preprocess_s = {timings['preprocess_s']:.3f}s")

torch.save(input_tensor, args.output_path)
print(f"[INFO] Saved preprocessed tensor to {args.output_path}")
