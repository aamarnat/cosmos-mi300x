"""stage_preprocess.py — Pipeline stage: input preprocessing.

Owns exactly one responsibility: load a raw tensor from disk, cast it to the
requested dtype, move it to the target device, and validate / normalise its
shape to 5-D (B, C, T, H, W).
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
    input_path: str,
    dtype: torch.dtype = torch.float16,
    device: str = "cuda:0",
) -> torch.Tensor:
    """Load, cast, place, and shape-validate a raw input tensor.

    Returns a 5-D ``(B, C, T, H, W)`` tensor on *device* in *dtype*.

    Raises:
        FileNotFoundError: *input_path* does not exist.
        ValueError:        File is not ``.pt``, or tensor is not 4-D / 5-D.
    """
    if not os.path.exists(input_path):
        raise FileNotFoundError(f"Input file not found: {input_path!r}")
    if not input_path.endswith(".pt"):
        raise ValueError(f"Expected a .pt file, got: {input_path!r}")

    print(f"[stage_preprocess] Loading tensor: {input_path}")
    tensor: torch.Tensor = torch.load(input_path, weights_only=True)

    tensor = tensor.to(dtype=dtype)
    tensor = tensor.to(device=device)

    if tensor.ndim == 4:
        tensor = tensor.unsqueeze(0)
    elif tensor.ndim != 5:
        raise ValueError(
            f"Expected 4-D (C,T,H,W) or 5-D (B,C,T,H,W) tensor, "
            f"got shape {tuple(tensor.shape)}"
        )

    print(
        f"[stage_preprocess] Ready — shape={tuple(tensor.shape)}, "
        f"dtype={tensor.dtype}, device={tensor.device}"
    )
    return tensor


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Standalone test: load and preprocess an input .pt tensor.",
    )
    parser.add_argument("--input", required=True, metavar="PATH",
                        help="Path to the input .pt tensor file.")
    parser.add_argument("--precision", default="fp16",
                        choices=sorted(PRECISION_MAP),
                        help="Target dtype (default: fp16).")
    parser.add_argument("--device", default="cuda:0",
                        help="Target device (default: cuda:0).")
    parser.add_argument("--output-path", default=None, metavar="PATH",
                        help="If set, save the preprocessed tensor here.")
    args = parser.parse_args()

    dtype = PRECISION_MAP[args.precision]

    # Timed section: GPU-synchronised wall-clock measurement.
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
