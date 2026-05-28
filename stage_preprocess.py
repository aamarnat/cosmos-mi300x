"""stage_preprocess.py — Pipeline stage: input preprocessing.

Load a .pt tensor, cast to requested dtype, move to device, and normalise
shape to 5-D (B, C, T, H, W).  No timing — callers handle that.
"""
from __future__ import annotations

import argparse
import os
import sys
import time

import torch

PRECISION_MAP: dict[str, torch.dtype] = {
    "fp16": torch.float16,
    "bf16": torch.bfloat16,
    "fp32": torch.float32,
}


def preprocess_input(
    input_path: str, dtype: torch.dtype = torch.float16, device: str = "cuda:0",
) -> torch.Tensor:
    """Load, cast, move, and shape-validate a .pt tensor to 5-D (B,C,T,H,W)."""
    if not os.path.exists(input_path):
        raise FileNotFoundError(f"Input file not found: {input_path!r}")
    if not input_path.endswith(".pt"):
        raise ValueError(f"Expected a .pt file, got: {input_path!r}")

    tensor: torch.Tensor = torch.load(input_path, weights_only=True)
    tensor = tensor.to(dtype=dtype).to(device=device)

    if tensor.ndim == 4:
        tensor = tensor.unsqueeze(0)
    elif tensor.ndim != 5:
        raise ValueError(
            f"Expected 4-D (C,T,H,W) or 5-D (B,C,T,H,W) tensor, "
            f"got shape {tuple(tensor.shape)}"
        )

    print(f"[stage_preprocess] shape={tuple(tensor.shape)} dtype={tensor.dtype} device={tensor.device}")
    return tensor


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Standalone test: preprocess a .pt tensor.")
    parser.add_argument("--input", required=True, metavar="PATH",
                        help="Path to the input .pt tensor file.")
    parser.add_argument("--precision", default="fp16", choices=sorted(PRECISION_MAP),
                        help="Target dtype (default: fp16).")
    parser.add_argument("--device", default="cuda:0", help="Target device (default: cuda:0).")
    parser.add_argument("--output-path", default=None, metavar="PATH",
                        help="If set, save the preprocessed tensor here.")
    args = parser.parse_args()

    dtype = PRECISION_MAP[args.precision]

    torch.cuda.synchronize(args.device)
    t0 = time.perf_counter()
    tensor = preprocess_input(args.input, dtype=dtype, device=args.device)
    torch.cuda.synchronize(args.device)
    elapsed = time.perf_counter() - t0

    print(f"shape   : {tuple(tensor.shape)}")
    print(f"dtype   : {tensor.dtype}")
    print(f"elapsed : {elapsed:.6f} s")

    if args.output_path:
        torch.save(tensor, args.output_path)
        print(f"Saved preprocessed tensor to {args.output_path}")

    sys.exit(0)
