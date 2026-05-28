"""preprocess_pipeline.py — tensor-preparation helpers, no CLI or I/O."""

from __future__ import annotations

import numpy as np
import torch
from PIL import Image

_PRECISION_MAP: dict[str, torch.dtype] = {
    "fp16": torch.float16,
    "bf16": torch.bfloat16,
    "fp32": torch.float32,
}


def preprocess_image(
    pil_image: Image.Image,
    target_size: tuple[int, int] = (1024, 576),
    precision: str = "fp32",
) -> torch.Tensor:
    """Resize, normalise, and upload a PIL image to GPU as a batched tensor.

    Args:
        pil_image:   Source image in any PIL-compatible mode.
        target_size: ``(width, height)`` for the resized output.
        precision:   One of ``'fp32'`` (default), ``'fp16'``, or ``'bf16'``.

    Returns:
        Float tensor of shape ``(1, C, H, W)`` on the current CUDA device.
    """
    # 1. Resize
    width, height = target_size
    pil_image = pil_image.resize((width, height), Image.LANCZOS)

    # 2. Numpy float32, scale [0, 255] → [-1, 1]
    arr = np.array(pil_image, dtype=np.float32) / 127.5 - 1.0

    # 3. Tensor with shape (1, C, H, W)
    tensor = torch.from_numpy(arr)          # (H, W, C)  or  (H, W)
    if tensor.ndim == 2:                    # grayscale → add channel dim
        tensor = tensor.unsqueeze(-1)
    tensor = tensor.permute(2, 0, 1)       # (C, H, W)
    tensor = tensor.unsqueeze(0)           # (1, C, H, W)

    # 4. Cast to requested precision
    dtype = _PRECISION_MAP.get(precision, torch.float32)
    tensor = tensor.to(dtype)

    # 5. Move to GPU
    tensor = tensor.cuda()

    return tensor
