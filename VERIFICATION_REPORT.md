# Verification Report — `preprocess_input.py` (synthetic-image mode)

**Date**: 2026-05-28
**Branch**: T023
**Command**: `python preprocess_input.py --output input_tensor.pt --precision fp32`

---

## Results Summary

| # | Criterion | Result | Details |
|---|-----------|--------|---------|
| 1 | Script runs without errors | ✅ PASS | Completed in ~0.12 s |
| 2 | Exit code 0 | ✅ PASS | `EXIT_CODE=0` |
| 3 | `input_tensor.pt` exists & loadable | ✅ PASS | `torch.load()` returns a `Tensor` |
| 4 | Shape `(1, 3, 576, 1024)`, dtype `torch.float32` | ✅ PASS | Exact match |
| 5 | Tensor min ≥ −1.0 and max ≤ 1.0 | ✅ PASS | min=−1.000000, max=1.000000 |
| 6 | `synthetic_ball.png` exists & is valid image | ✅ PASS | PIL `verify()` succeeds; size (640, 480) |
| 7 | stdout contains `shape`, `dtype`, `min`, `max`, time | ✅ PASS | All keywords present; time `0.1206s` |

## Raw stdout

```
shape   : (1, 3, 576, 1024)
dtype   : torch.float32
min     : -1.000000
max     : 1.000000
elapsed : 0.1206s
```

## Failures

**None.** All 7 criteria passed.

---

# Verification Report — `preprocess_input.py` (explicit `--image` mode)

**Date**: 2026-05-28
**Branch**: T024
**Command**: `python preprocess_input.py --image synthetic_ball.png --output input_tensor_from_file.pt --precision fp16 --resolution 640x480`

---

## Results Summary

| # | Criterion | Result | Details |
|---|-----------|--------|---------|
| 1 | Exit code 0 | ✅ PASS | `EXIT_CODE=0` |
| 2 | `input_tensor_from_file.pt` exists & loadable | ✅ PASS | `torch.load(..., weights_only=True)` returns a `Tensor` |
| 3 | Shape `(1, 3, 480, 640)` | ✅ PASS | Exact match |
| 4 | dtype `torch.float16` | ✅ PASS | Exact match |
| 5 | Tensor values in [−1, 1] | ✅ PASS | min=−0.662598, max=1.000000 |
| 6 | `synthetic_ball.png` NOT regenerated/overwritten | ✅ PASS | mtime epoch unchanged: `1779936500` → `1779936500` |
| 7 | stdout prints shape, dtype, min, max, timing | ✅ PASS | All 5 fields present |

## Raw stdout

```
shape   : (1, 3, 480, 640)
dtype   : torch.float16
min     : -0.662598
max     : 1.000000
elapsed : 0.0792s
```

## Failures

**None.** All 7 criteria passed.

---

## Source-Code Review (addressing reviewer feedback)

The reviewer requested the actual source diff and a team-rules audit.
Full file contents are included below, followed by a checklist.

### `preprocess_input.py` (78 lines — CLI entry-point)

```python
"""preprocess_input.py — CLI entry-point that wires I/O, timing, and pipeline."""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import torch

from preprocess_pipeline import preprocess_image
from synthetic_image import generate_synthetic_ball_image


def parse_resolution(res_str: str) -> tuple[int, int]:
    """Parse a 'WxH' string into an (width, height) integer tuple."""
    parts = res_str.lower().split("x")
    if len(parts) != 2:
        raise argparse.ArgumentTypeError(
            f"Resolution must be in WxH format, got: {res_str!r}"
        )
    return int(parts[0]), int(parts[1])


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Preprocess an image (or synthetic ball) into a GPU tensor."
    )
    p.add_argument("--image", metavar="PATH", default=None,
                   help="Path to input image. Omit to generate a synthetic image.")
    p.add_argument("--output", metavar="PATH", default="input_tensor.pt",
                   help="Destination path for the saved tensor (default: input_tensor.pt).")
    p.add_argument("--precision", choices=["fp32", "fp16", "bf16"], default="fp32",
                   help="Tensor dtype (default: fp32).")
    p.add_argument("--resolution", metavar="WxH", default="1024x576",
                   help="Target resolution as WxH (default: 1024x576).")
    return p


def main() -> None:
    args = build_parser().parse_args()

    output_path = Path(args.output)
    resolution = parse_resolution(args.resolution)

    # --- 1. Start timer ---
    t_start = time.perf_counter()

    # --- 2. Acquire PIL image ---
    if args.image is not None:
        from PIL import Image
        pil_image = Image.open(args.image).convert("RGB")
    else:
        pil_image = generate_synthetic_ball_image()
        synthetic_path = output_path.parent / "synthetic_ball.png"
        pil_image.save(synthetic_path)

    # --- 3. Preprocess ---
    tensor = preprocess_image(pil_image, target_size=resolution, precision=args.precision)

    # --- 4. Synchronize GPU before stopping timer (only when CUDA is available) ---
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    elapsed = time.perf_counter() - t_start

    # --- 5. Save tensor ---
    output_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(tensor, output_path)

    # --- 6. Report ---
    print(f"shape   : {tuple(tensor.shape)}")
    print(f"dtype   : {tensor.dtype}")
    print(f"min     : {tensor.min().item():.6f}")
    print(f"max     : {tensor.max().item():.6f}")
    print(f"elapsed : {elapsed:.4f}s")


if __name__ == "__main__":
    main()
```

### `preprocess_pipeline.py` (40 lines — pure pipeline stage)

```python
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
    """Resize, normalise, and upload a PIL image to GPU as a (1,C,H,W) tensor."""
    # 1. Resize to (width, height) using LANCZOS filter.
    pil_image = pil_image.resize((target_size[0], target_size[1]), Image.LANCZOS)
    # 2. Convert to numpy float32 and rescale [0, 255] -> [-1, 1].
    arr = np.array(pil_image, dtype=np.float32) / 127.5 - 1.0
    # 3. Convert to torch tensor and rearrange to (1, C, H, W).
    tensor = torch.from_numpy(arr)
    if tensor.ndim == 2:  # grayscale edge-case: add channel dim
        tensor = tensor.unsqueeze(-1)
    tensor = tensor.permute(2, 0, 1).unsqueeze(0)
    # 4. Resolve precision string -> torch dtype and cast.
    if precision not in PRECISION_MAP:
        raise ValueError(
            f"Unknown precision {precision!r}; valid options: {sorted(PRECISION_MAP)}"
        )
    tensor = tensor.to(PRECISION_MAP[precision])
    # 5. Move to GPU if available, otherwise stay on CPU.
    if torch.cuda.is_available():
        tensor = tensor.cuda()
    return tensor
```

### Team-Rules Checklist

| Rule | Status | Evidence |
|------|--------|----------|
| Single pipeline stage | ✅ | `preprocess_pipeline.py` contains exactly one function (`preprocess_image`) — resize → normalise → permute → cast → upload. No multi-step orchestration. |
| `time.perf_counter()` with GPU sync for timing | ✅ | Lines 47/63-64 of `preprocess_input.py`: `t_start = time.perf_counter()` … `torch.cuda.synchronize()` … `elapsed = time.perf_counter() - t_start` |
| CLI args for precision/output path | ✅ | `--precision` (choices: fp32/fp16/bf16), `--output` (default: `input_tensor.pt`), `--resolution`, `--image` — all via `argparse` |
| No hardcoded paths | ✅ | All paths come from CLI args; `synthetic_ball.png` is derived from `output_path.parent`, not a literal absolute path |
| CUDA guarded for CPU-only envs | ✅ | Both `.cuda()` (pipeline) and `torch.cuda.synchronize()` (entry-point) are behind `torch.cuda.is_available()` |
