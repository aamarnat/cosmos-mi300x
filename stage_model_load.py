"""stage_model_load.py — Pipeline stage: load Cosmos 2.5 Predict 14B weights.

This module owns exactly one responsibility: deserialise a Cosmos checkpoint
from disk and return a ready-to-use ``nn.Module`` in eval mode.

Timing is intentionally *absent* here — callers wrap this function with
``GpuTimer`` (from ``timing_utils``) so that timing policy stays in one place.

Usage (standalone test)
-----------------------
    python stage_model_load.py --model-path /mnt/checkpoints/cosmos_predict_14b.pt
    python stage_model_load.py --model-path /path/to/model --device cuda:1
    COSMOS_MODEL_PATH=/mnt/ckpt/model.pt python stage_model_load.py
"""
from __future__ import annotations

import argparse
import os
import sys

import torch
import torch.nn as nn


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _resolve_model_path(model_path: str | None) -> str:
    """Return *model_path* if given, else fall back to ``COSMOS_MODEL_PATH`` env var.

    Raises ``ValueError`` when neither source provides a value.
    """
    path = model_path or os.environ.get("COSMOS_MODEL_PATH")
    if not path:
        raise ValueError(
            "No model path supplied. Pass --model-path or set the "
            "COSMOS_MODEL_PATH environment variable."
        )
    return path


def _try_cosmos_api_load(resolved_path: str) -> nn.Module | None:
    """Attempt to load the model via the official Cosmos checkpoint API.

    Returns ``None`` when the Cosmos package is not installed, allowing the
    caller to fall back to ``torch.load``.
    """
    # The official Cosmos 2.5 package exposes different entry-points depending
    # on the release; we probe the most likely candidates in order.
    try:
        # cosmos_predict2 (newer SDK name)
        from cosmos_predict2.checkpoint import load_checkpoint  # type: ignore
        return load_checkpoint(resolved_path)
    except ImportError:
        pass

    try:
        # cosmos_predict (older SDK name)
        from cosmos_predict.checkpoint import load_checkpoint  # type: ignore
        return load_checkpoint(resolved_path)
    except ImportError:
        pass

    try:
        # Top-level cosmos package
        from cosmos.checkpoint import load_checkpoint  # type: ignore
        return load_checkpoint(resolved_path)
    except ImportError:
        pass

    return None  # Cosmos SDK not available


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def load_cosmos_model(
    model_path: str | None = None,
    device: str = "cuda:0",
    dtype: torch.dtype = torch.float16,
) -> nn.Module:
    """Load Cosmos 2.5 Predict 14B weights and return a ready ``nn.Module``.

    Parameters
    ----------
    model_path:
        Filesystem path to the Cosmos checkpoint.  When ``None`` or an empty
        string, the function falls back to the ``COSMOS_MODEL_PATH``
        environment variable.
    device:
        Target PyTorch device string, e.g. ``"cuda:0"`` or ``"cpu"``.
    dtype:
        Target floating-point dtype (default ``torch.float16``).

    Returns
    -------
    nn.Module
        The loaded model, cast to *dtype*, moved to *device*, and set to
        ``eval()`` mode.

    Raises
    ------
    ValueError
        When no model path can be resolved from arguments or environment.
    FileNotFoundError
        When the resolved path does not exist on disk.
    """
    # 1. Resolve path — argument takes precedence over env var.
    resolved_path = _resolve_model_path(model_path)
    if not os.path.exists(resolved_path):
        raise FileNotFoundError(
            f"Cosmos checkpoint not found at: {resolved_path!r}"
        )

    print(f"[stage_model_load] Loading checkpoint: {resolved_path}")

    # 2. Try the official Cosmos API first; fall back to torch.load.
    model: nn.Module | None = _try_cosmos_api_load(resolved_path)

    if model is None:
        print(
            "[stage_model_load] Cosmos SDK not found — "
            "falling back to torch.load(weights_only=True)"
        )
        raw = torch.load(resolved_path, map_location="cpu", weights_only=True)

        # ``torch.load`` may return a bare state-dict or a wrapped object.
        # If it's an nn.Module we use it directly; otherwise we expect the
        # caller's checkpoint to be an nn.Module serialised via torch.save.
        if isinstance(raw, nn.Module):
            model = raw
        else:
            raise TypeError(
                "torch.load returned an unexpected type "
                f"({type(raw).__name__!r}).  The Cosmos SDK is required to "
                "reconstruct the model architecture from a state-dict alone."
            )

    # 3. Cast to the requested dtype.
    model = model.to(dtype=dtype)

    # 4. Move to the target device.
    model = model.to(device=device)

    # 5. Switch to inference mode.
    model.eval()

    print(
        f"[stage_model_load] Model ready — "
        f"dtype={dtype}, device={device}, mode=eval"
    )
    return model


# ---------------------------------------------------------------------------
# Standalone CLI (for manual integration testing only)
# ---------------------------------------------------------------------------

def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Standalone test for the model-loading stage. "
            "Loads a Cosmos 2.5 Predict 14B checkpoint and prints a summary."
        ),
    )
    parser.add_argument(
        "--model-path",
        type=str,
        default=None,
        help=(
            "Path to the Cosmos checkpoint file. "
            "Falls back to the COSMOS_MODEL_PATH environment variable when omitted."
        ),
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cuda:0",
        help="PyTorch device string (default: cuda:0).",
    )
    parser.add_argument(
        "--dtype",
        type=str,
        default="fp16",
        choices=["fp16", "bf16", "fp32"],
        help="Model weight dtype (default: fp16).",
    )
    return parser


if __name__ == "__main__":
    _DTYPE_MAP: dict[str, torch.dtype] = {
        "fp16": torch.float16,
        "bf16": torch.bfloat16,
        "fp32": torch.float32,
    }

    args = _build_parser().parse_args()

    # Import GpuTimer for standalone timing output (caller pattern).
    from timing_utils import GpuTimer, print_timing_summary  # noqa: E402

    torch_dtype = _DTYPE_MAP[args.dtype]

    with GpuTimer() as t:
        model = load_cosmos_model(
            model_path=args.model_path,
            device=args.device,
            dtype=torch_dtype,
        )

    timing = {"model_load": t.elapsed}
    print()
    print_timing_summary(timing)

    # Brief model summary.
    num_params = sum(p.numel() for p in model.parameters())
    print(f"\nParameter count : {num_params:,}")
    print(f"Training mode   : {model.training}")
    sys.exit(0)
