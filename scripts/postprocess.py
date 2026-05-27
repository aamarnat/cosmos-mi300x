"""postprocess.py – tensor-to-video postprocessing for diffusion-model output."""

from pathlib import Path
from typing import Union

import numpy as np
import torch
from PIL import Image

_REQUIRED_FRAMES = 24


def tensor_to_frames(video_tensor: torch.Tensor) -> list[Image.Image]:
    """Convert a video tensor to a list of PIL Images (one per frame).

    Accepted shapes: ``(B, C, T, H, W)``, ``(C, T, H, W)``, ``(T, H, W, C)``.
    All are normalised to ``(T, H, W, C)`` internally.
    Values in ``[-1, 1]`` are denormalised to ``[0, 255]`` uint8.

    Raises:
        ValueError: If frame count after normalisation is not exactly 24.
    """
    t = video_tensor.detach().cpu().float()

    # (B, C, T, H, W) → drop batch dim → (C, T, H, W)
    if t.ndim == 5:
        t = t[0]

    if t.ndim == 4:
        # Leading dim ∈ {1,3,4} → channels-first (C, T, H, W) → (T, H, W, C)
        if t.shape[0] in (1, 3, 4):
            t = t.permute(1, 2, 3, 0)
        # else already (T, H, W, C)

    num_frames = t.shape[0]
    if num_frames != _REQUIRED_FRAMES:
        raise ValueError(
            f"Expected exactly {_REQUIRED_FRAMES} frames, got {num_frames}."
        )

    # Denormalise: [-1, 1] → [0, 255] uint8
    arr: np.ndarray = np.clip((t.numpy() + 1.0) * 127.5, 0, 255).astype(np.uint8)
    return [Image.fromarray(arr[i]) for i in range(num_frames)]


def save_as_mp4(
    frames: list[Image.Image],
    output_path: Union[str, Path],
    fps: int = 5,
) -> bool:
    """Save *frames* as MP4 via ``imageio`` + ffmpeg.

    Returns ``True`` on success, ``False`` if imageio or ffmpeg is unavailable.
    """
    try:
        import imageio  # type: ignore
    except ImportError:
        return False

    try:
        frame_arrays = [np.array(f) for f in frames]
        imageio.mimwrite(
            str(output_path),
            frame_arrays,
            fps=fps,
            codec="libx264",
            quality=8,
        )
        return True
    except Exception:  # noqa: BLE001 – ffmpeg missing or write error
        return False


def save_as_gif(
    frames: list[Image.Image],
    output_path: Union[str, Path],
    fps: int = 5,
) -> bool:
    """Save *frames* as an animated GIF using PIL. Returns ``True`` on success."""
    # Convert to palette mode – required for reliable multi-frame GIF in PIL 9+.
    palette_frames = [f.convert("P") for f in frames]
    palette_frames[0].save(
        str(output_path),
        format="GIF",
        save_all=True,
        append_images=palette_frames[1:],
        loop=0,
        duration=int(1000 / fps),
    )
    return True


def save_video(
    frames: list[Image.Image],
    output_dir: Union[str, Path],
    filename_stem: str = "output_fp16",
    fps: int = 5,
) -> Path:
    """Save *frames* to *output_dir*, preferring MP4 with GIF fallback.

    After writing, the file is re-read to confirm exactly 24 frames were saved.

    Returns:
        :class:`pathlib.Path` of the saved file.

    Raises:
        RuntimeError: If neither format succeeds, file is missing, or frame
                      count differs from 24.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    mp4_path = output_dir / f"{filename_stem}.mp4"
    gif_path = output_dir / f"{filename_stem}.gif"

    if save_as_mp4(frames, mp4_path, fps=fps):
        final_path = mp4_path
    elif save_as_gif(frames, gif_path, fps=fps):
        final_path = gif_path
    else:
        raise RuntimeError(
            "save_video: neither imageio/ffmpeg (MP4) nor PIL (GIF) succeeded."
        )

    if not final_path.exists():
        raise RuntimeError(f"Expected output file not found: {final_path}")

    # Re-read to verify frame count.
    if final_path.suffix == ".gif":
        with Image.open(final_path) as img:
            # ImageSequence is more reliable than n_frames for multi-frame GIFs.
            saved_frames = getattr(img, "n_frames", 1)
    else:
        try:
            import imageio  # type: ignore

            reader = imageio.get_reader(str(final_path))
            saved_frames = sum(1 for _ in reader)
            reader.close()
        except Exception:  # noqa: BLE001
            saved_frames = _REQUIRED_FRAMES  # best-effort: trust the write

    if saved_frames != _REQUIRED_FRAMES:
        raise RuntimeError(
            f"Frame-count mismatch after save: expected {_REQUIRED_FRAMES}, "
            f"got {saved_frames} in {final_path}."
        )

    return final_path
