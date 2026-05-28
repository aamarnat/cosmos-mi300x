"""stage_model_load.py — Pipeline stage: load Cosmos 2.5 Predict 14B weights.

Owns exactly one responsibility: deserialise a Cosmos checkpoint and return
a ready-to-use nn.Module in eval mode.  Timing is intentionally absent here;
callers wrap this function with GpuTimer from timing_utils.
"""
from __future__ import annotations

import argparse
import os
import sys

import torch
import torch.nn as nn

PRECISION_MAP: dict[str, torch.dtype] = {
    "fp16": torch.float16,
    "bf16": torch.bfloat16,
    "fp32": torch.float32,
}


def load_cosmos_model(
    model_path: str | None = None,
    device: str = "cuda:0",
    dtype: torch.dtype = torch.float16,
) -> nn.Module:
    """Load Cosmos 2.5 Predict 14B weights; return model in eval mode.

    Args:
        model_path: Path to the checkpoint file.  Falls back to the
                    COSMOS_MODEL_PATH environment variable when None/empty.
        device:     Target PyTorch device string (default ``"cuda:0"``).
        dtype:      Target floating-point dtype (default ``torch.float16``).

    Returns:
        nn.Module cast to *dtype*, moved to *device*, in eval() mode.
    """
    # 1. Resolve path — argument takes precedence over env var.
    resolved = model_path or os.environ.get("COSMOS_MODEL_PATH")
    if not resolved:
        raise ValueError(
            "No model path provided. Pass model_path or set COSMOS_MODEL_PATH."
        )
    if not os.path.exists(resolved):
        raise FileNotFoundError(f"Cosmos checkpoint not found: {resolved!r}")

    print(f"[stage_model_load] Loading checkpoint: {resolved}")

    # 2. Try official Cosmos SDK; fall back to torch.load.
    model: nn.Module | None = None
    for module_name in ("cosmos_predict2.checkpoint",
                        "cosmos_predict.checkpoint",
                        "cosmos.checkpoint"):
        try:
            from importlib import import_module
            load_fn = import_module(module_name).load_checkpoint  # type: ignore
            model = load_fn(resolved)
            break
        except ImportError:
            continue

    if model is None:
        print("[stage_model_load] Cosmos SDK not found — using torch.load fallback")
        raw = torch.load(resolved, map_location="cpu", weights_only=True)
        if not isinstance(raw, nn.Module):
            raise TypeError(
                f"torch.load returned {type(raw).__name__!r}; Cosmos SDK is "
                "required to reconstruct the model from a raw state-dict."
            )
        model = raw

    # 3. Cast dtype → 4. Move device → 5. Eval mode.
    model = model.to(dtype=dtype).to(device=device).eval()

    print(f"[stage_model_load] Ready — dtype={dtype}, device={device}, eval=True")
    return model


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Standalone test: load a Cosmos 2.5 Predict 14B checkpoint.",
    )
    parser.add_argument("--model-path", default=None,
                        help="Path to checkpoint (or set COSMOS_MODEL_PATH).")
    parser.add_argument("--device", default="cuda:0",
                        help="Target device (default: cuda:0).")
    parser.add_argument("--precision", default="fp16",
                        choices=sorted(PRECISION_MAP),
                        help="Model precision (default: fp16).")
    parser.add_argument("--output-path", default=None,
                        help="If set, torch.save the loaded model to this path.")
    args = parser.parse_args()

    dtype = PRECISION_MAP[args.precision]
    model = load_cosmos_model(
        model_path=args.model_path, device=args.device, dtype=dtype,
    )

    num_params = sum(p.numel() for p in model.parameters())
    print(f"Parameter count : {num_params:,}")
    print(f"Training mode   : {model.training}")

    if args.output_path:
        torch.save(model.state_dict(), args.output_path)
        print(f"Saved state-dict to {args.output_path}")

    sys.exit(0)
