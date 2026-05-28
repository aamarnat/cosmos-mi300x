"""stage_preprocess.py — Pipeline stage: input preprocessing.

Owns exactly one responsibility: load a raw tensor from disk, cast it to the
requested dtype, move it to the target device, and validate / normalise its
shape.  Timing is intentionally absent here; callers wrap this function with
GpuTimer from timing_utils.
"""
from __future__ import annotations

import argparse
import os
import sys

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

    Args:
        input_path: Path to a ``.pt`` file produced by an upstream stage.
        dtype:      Target floating-point dtype (default ``torch.float16``).
        device:     Target PyTorch device string (default ``"cuda:0"``).

    Returns:
        A 5-D tensor with shape ``(B, C, T, H, W)`` on *device* cast to *dtype*.

    Raises:
        FileNotFoundError: *input_path* does not exist.
        ValueError:        File does not end with ``.pt``, or tensor is not 4-D/5-D.
    """
    # 1. Validate path and extension.
    if not os.path.exists(input_path):
        raise FileNotFoundError(f"Input file not found: {input_path!r}")
    if not input_path.endswith(".pt"):
        raise ValueError(
            f"Expected a .pt file, got: {input_path!r}"
        )

    print(f"[stage_preprocess] Loading tensor: {input_path}")
    tensor: torch.Tensor = torch.load(input_path, weights_only=True)

    # 2. Cast to target dtype.
    tensor = tensor.to(dtype=dtype)

    # 3. Move to target device.
    tensor = tensor.to(device=device)

    # 4. Validate and normalise shape.
    if tensor.ndim == 4:
        # (C, T, H, W) → (1, C, T, H, W)
        tensor = tensor.unsqueeze(0)
    elif tensor.ndim != 5:
        raise ValueError(
            f"Expected a 4-D (C, T, H, W) or 5-D (B, C, T, H, W) tensor, "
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
    parser.add_argument(
        "--input", required=True, metavar="PATH",
        help="Path to the input .pt tensor file.",
    )
    parser.add_argument(
        "--precision", default="fp16", choices=sorted(PRECISION_MAP),
        help="Target dtype (default: fp16).",
    )
    parser.add_argument(
        "--device", default="cuda:0",
        help="Target device (default: cuda:0).",
    )
    args = parser.parse_args()

    dtype = PRECISION_MAP[args.precision]
    tensor = preprocess_input(args.input, dtype=dtype, device=args.device)

    print(f"shape : {tuple(tensor.shape)}")
    print(f"dtype : {tensor.dtype}")

    sys.exit(0)
