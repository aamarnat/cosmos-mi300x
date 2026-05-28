"""preprocess_pipeline.py — tensor-preparation helpers (pure library code)."""
from __future__ import annotations

import numpy as np
import torch
from PIL import Image

_PRECISION_MAP: dict[str, torch.dtype] = {
    "fp16": torch.float16, "bf16": torch.bfloat16, "fp32": torch.float32,
}


def preprocess_image(
    pil_image: Image.Image,
    target_size: tuple[int, int] = (1024, 576),
    precision: str = "fp32",
) -> torch.Tensor:
    """Resize, normalise, and upload a PIL image to GPU as a ``(1,C,H,W)`` tensor."""
    # 1. Resize
    width, height = target_size
    pil_image = pil_image.resize((width, height), Image.LANCZOS)
    # 2. Numpy float32, scale [0,255] → [-1,1]
    arr = np.array(pil_image, dtype=np.float32) / 127.5 - 1.0
    # 3. Tensor with shape (1, C, H, W)
    tensor = torch.from_numpy(arr)
    if tensor.ndim == 2:                    # grayscale → add channel dim
        tensor = tensor.unsqueeze(-1)
    tensor = tensor.permute(2, 0, 1).unsqueeze(0)
    # 4. Cast to requested precision
    if precision not in _PRECISION_MAP:
        raise ValueError(
            f"Unknown precision {precision!r}; expected one of {sorted(_PRECISION_MAP)}"
        )
    tensor = tensor.to(_PRECISION_MAP[precision])
    # 5. Move to GPU
    return tensor.cuda()


if __name__ == "__main__":  # pragma: no cover — thin CLI wrapper
    import argparse, pathlib
    ap = argparse.ArgumentParser(description="Preprocess an image to a .pt tensor.")
    ap.add_argument("image", help="Path to source image")
    ap.add_argument("--precision", default="fp32", choices=sorted(_PRECISION_MAP))
    ap.add_argument("--output-path", default="preprocessed.pt", help="Destination .pt file")
    args = ap.parse_args()
    t = preprocess_image(Image.open(args.image).convert("RGB"), precision=args.precision)
    torch.save(t, pathlib.Path(args.output_path))
    print(f"Saved {tuple(t.shape)} {t.dtype} tensor → {args.output_path}")
