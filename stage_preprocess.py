"""stage_preprocess.py — Pipeline stage: input preprocessing.

Load a .pt tensor, cast to the requested dtype, move to device, and
normalise shape to 5-D (B, C, T, H, W).

The public function ``preprocess_input`` contains **no** timing logic;
timing is the caller's responsibility (see the ``__main__`` block for an
example that follows team GPU-synced timing rules).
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
    """Load, cast, move, and shape-validate a .pt tensor to 5-D (B,C,T,H,W).

    Args:
        input_path: Filesystem path to a ``.pt`` file.
        dtype:      Target floating-point dtype (default ``torch.float16``).
        device:     Target PyTorch device string (default ``"cuda:0"``).

    Returns:
        A 5-D ``(B, C, T, H, W)`` tensor on *device* with *dtype*.

    Raises:
        FileNotFoundError: If *input_path* does not exist on disk.
        ValueError: If *input_path* does not end with ``.pt``, or if
                    the loaded tensor is not 4-D or 5-D.
    """
    # 1. Validate path.
    if not os.path.exists(input_path):
        raise FileNotFoundError(f"Input file not found: {input_path!r}")
    if not input_path.endswith(".pt"):
        raise ValueError(f"Expected a .pt file, got: {input_path!r}")

    # 2. Load tensor (safe weights-only).
    tensor: torch.Tensor = torch.load(input_path, weights_only=True)

    # 3. Cast dtype.
    tensor = tensor.to(dtype=dtype)

    # 4. Move to device.
    tensor = tensor.to(device=device)

    # 5. Validate / normalise shape.
    if tensor.ndim == 4:
        tensor = tensor.unsqueeze(0)
    elif tensor.ndim != 5:
        raise ValueError(
            f"Expected 4-D (C,T,H,W) or 5-D (B,C,T,H,W) tensor, "
            f"got {tensor.ndim}-D with shape {tuple(tensor.shape)}"
        )

    # 6. Return.
    return tensor


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Pipeline stage: preprocess a .pt input tensor.",
    )
    parser.add_argument("--input", required=True, metavar="PATH",
                        help="Path to the input .pt tensor file.")
    parser.add_argument("--precision", default="fp16",
                        choices=sorted(PRECISION_MAP),
                        help="Target dtype (default: fp16).")
    parser.add_argument("--output-path", required=True, metavar="PATH",
                        help="Path to save the preprocessed tensor.")
    args = parser.parse_args()

    dtype = PRECISION_MAP[args.precision]

    # GPU-synced timing (team rules).
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    tensor = preprocess_input(args.input, dtype=dtype)
    torch.cuda.synchronize()
    t1 = time.perf_counter()

    print(f"preprocess elapsed: {t1 - t0:.4f}s")
    print(f"shape: {tuple(tensor.shape)}")
    print(f"dtype: {tensor.dtype}")

    torch.save(tensor, args.output_path)
    print(f"Saved preprocessed tensor to {args.output_path}")

    sys.exit(0)
