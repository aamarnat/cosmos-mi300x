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
