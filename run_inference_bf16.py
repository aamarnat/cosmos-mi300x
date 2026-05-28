#!/usr/bin/env python3
"""run_inference_bf16.py — End-to-end BF16 inference for Cosmos 2.5 Predict 14B.

This script loads a preprocessed input tensor, runs the Cosmos model in BF16
precision, and writes the decoded video frames to an output file.

Usage::

    python run_inference_bf16.py \\
        --model-path /path/to/cosmos.pt \\
        --input input_tensor.pt \\
        --output output_bf16.mp4 \\
        --timing-output timing_bf16.json

Alternatively, export COSMOS_MODEL_PATH instead of passing --model-path.

BF16 requires Ampere (sm_80+) or newer on CUDA, or an equivalent ROCm target.
The script will abort with a clear message if the current GPU does not support
BF16.
"""

# ---------------------------------------------------------------------------
# HIP/ROCm compatibility patches — must be applied before importing torch.
# ---------------------------------------------------------------------------
import hip_compat  # noqa: F401  (side-effectful: patches flash_attn, xformers, autocast)

# ---------------------------------------------------------------------------
# Standard-library imports
# ---------------------------------------------------------------------------
import argparse
import json
import os
import time

# ---------------------------------------------------------------------------
# Third-party imports
# ---------------------------------------------------------------------------
import torch

# ---------------------------------------------------------------------------
# Argument parsing
# ---------------------------------------------------------------------------
parser = argparse.ArgumentParser(
    description="BF16 inference script for Cosmos 2.5 Predict 14B.",
    formatter_class=argparse.ArgumentDefaultsHelpFormatter,
)
parser.add_argument(
    "--model-path",
    type=str,
    default=os.environ.get("COSMOS_MODEL_PATH") or None,
    required=not bool(os.environ.get("COSMOS_MODEL_PATH")),
    metavar="PATH",
    help=(
        "Path to the Cosmos checkpoint file. "
        "May also be supplied via the COSMOS_MODEL_PATH environment variable."
    ),
)
parser.add_argument(
    "--input",
    type=str,
    default="input_tensor.pt",
    metavar="PATH",
    help="Path to the preprocessed input tensor (.pt file).",
)
parser.add_argument(
    "--output",
    type=str,
    default="output_bf16.mp4",
    metavar="PATH",
    help="Destination path for the decoded output video.",
)
parser.add_argument(
    "--timing-output",
    type=str,
    default="timing_bf16.json",
    metavar="PATH",
    help="Destination path for the JSON timing report.",
)
args = parser.parse_args()

# ---------------------------------------------------------------------------
# BF16 hardware guard
# ---------------------------------------------------------------------------
assert torch.cuda.is_bf16_supported(), "BF16 not supported on this GPU"

# ---------------------------------------------------------------------------
# Precision constant
# ---------------------------------------------------------------------------
print("[INFO] Running in BF16 mode")

DTYPE = torch.bfloat16
