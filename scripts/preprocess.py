"""preprocess.py – PIL-image preprocessing for diffusion-model inference."""

import time

import numpy as np
import torch
from PIL import Image


def preprocess_image(
    pil_image: Image.Image,
    target_height: int = 1024,
    target_width: int = 1024,
    dtype: torch.dtype = torch.float16,
) -> tuple[torch.Tensor, float]:
    """Resize and normalise a PIL image into a model-ready tensor.

    Steps: resize (Lanczos) → numpy uint8 → float32 tensor →
    [0,255]→[0,1]→[-1,1] normalisation → (1,C,H,W) → cast to *dtype*.
    Raises ``ValueError`` on any shape or dtype mismatch (no silent failures).

    Returns:
        tensor:  Preprocessed image tensor of shape (1, 3, H, W).
        elapsed: Wall-clock seconds spent in this section, measured with
                 ``time.perf_counter()`` per project timing conventions.
    """
    t0 = time.perf_counter()

    # 1. Resize to target spatial dimensions.
    resized: Image.Image = pil_image.resize(
        (target_width, target_height), resample=Image.LANCZOS
    )

    # 2. NumPy array: uint8, shape (H, W, C).
    arr: np.ndarray = np.array(resized, dtype=np.uint8)

    # 3. Tensor + two-step normalisation.
    tensor: torch.Tensor = torch.from_numpy(arr).float()  # (H, W, C)
    tensor = tensor / 255.0          # [0, 255] → [0.0, 1.0]
    tensor = tensor * 2.0 - 1.0     # [0.0, 1.0] → [-1.0, 1.0]

    # 4. Rearrange to NCHW batch format.
    tensor = tensor.permute(2, 0, 1).unsqueeze(0)  # (1, C, H, W)

    # 5. Cast to the requested dtype.
    tensor = tensor.to(dtype)

    # 6. Strict output validation — raise on any mismatch.
    expected_shape = (1, 3, target_height, target_width)
    if tuple(tensor.shape) != expected_shape:
        raise ValueError(
            f"Shape mismatch: expected {expected_shape}, got {tuple(tensor.shape)}"
        )
    if tensor.dtype != dtype:
        raise ValueError(
            f"dtype mismatch: expected {dtype}, got {tensor.dtype}"
        )

    elapsed = time.perf_counter() - t0
    return tensor, elapsed
