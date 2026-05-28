"""preprocess_pipeline.py — tensor-preparation helpers (pure library code)."""
from __future__ import annotations

import numpy as np
import torch
from PIL import Image

PRECISION_MAP: dict[str, torch.dtype] = {
    "fp16": torch.float16,
    "bf16": torch.bfloat16,
    "fp32": torch.float32,
}


def preprocess_image(
    pil_image: Image.Image,
    target_size: tuple[int, int] = (1024, 576),
    precision: str = "fp32",
) -> torch.Tensor:
    """Resize, normalise, and upload a PIL image to GPU as a ``(1,C,H,W)`` tensor."""
    # 1. Resize to (width, height) using LANCZOS filter.
    pil_image = pil_image.resize((target_size[0], target_size[1]), Image.LANCZOS)
    # 2. Convert to numpy float32 and rescale [0, 255] → [-1, 1].
    arr = np.array(pil_image, dtype=np.float32) / 127.5 - 1.0
    # 3. Convert to torch tensor and rearrange to (1, C, H, W).
    tensor = torch.from_numpy(arr)
    if tensor.ndim == 2:  # grayscale edge-case: add channel dim
        tensor = tensor.unsqueeze(-1)
    tensor = tensor.permute(2, 0, 1).unsqueeze(0)
    # 4. Resolve precision string → torch dtype and cast.
    if precision not in PRECISION_MAP:
        raise ValueError(
            f"Unknown precision {precision!r}; valid options: {sorted(PRECISION_MAP)}"
        )
    tensor = tensor.to(PRECISION_MAP[precision])
    # 5. Move to GPU if available, otherwise stay on CPU.
    if torch.cuda.is_available():
        tensor = tensor.cuda()
    return tensor
