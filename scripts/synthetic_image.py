"""synthetic_image.py – PIL-only helpers for generating or loading input images."""

import os
from PIL import Image, ImageDraw


def generate_ball_on_table(width: int = 640, height: int = 480) -> Image.Image:
    """Return a synthetic PIL RGB image: a red ball resting on a brown table.

    Scene layout (top → bottom):
      - Light-blue background fills the full canvas.
      - A brown/tan table occupies the lower ~35 % of the frame.
      - A red circle sits on the table surface, horizontally centred.
    """
    img = Image.new("RGB", (width, height), color=(173, 216, 230))  # light blue bg
    draw = ImageDraw.Draw(img)

    # Table surface (brown rectangle, lower 35 %)
    table_top_y = int(height * 0.65)
    draw.rectangle([(0, table_top_y), (width - 1, height - 1)], fill=(139, 90, 43))

    # Tan highlight strip along the table's top edge
    hl = max(4, int(height * 0.018))
    draw.rectangle([(0, table_top_y), (width - 1, table_top_y + hl)], fill=(180, 130, 70))

    # Red ball sitting on the table (centre-x, tangent to the table top)
    r = int(min(width, height) * 0.10)
    cx, cy = width // 2, table_top_y - r
    draw.ellipse([cx - r, cy - r, cx + r, cy + r],
                 fill=(210, 30, 30), outline=(140, 10, 10), width=2)

    # Small specular highlight on the ball
    hr = max(2, r // 5)
    hx, hy = cx - r // 4, cy - r // 4
    draw.ellipse([hx - hr, hy - hr, hx + hr, hy + hr], fill=(255, 160, 160))

    return img


def load_or_generate_image(input_path: str | None = None) -> Image.Image:
    """Return a PIL RGB image from *input_path*, or a synthetic fallback.

    Args:
        input_path: Path to an existing image file, or ``None`` to generate
                    a synthetic ball-on-table scene.

    Returns:
        ``PIL.Image.Image`` in RGB mode.

    Raises:
        FileNotFoundError: If *input_path* is supplied but does not exist.
    """
    if input_path is not None:
        if not os.path.exists(input_path):
            raise FileNotFoundError(f"Input image not found: {input_path!r}")
        return Image.open(input_path).convert("RGB")

    print("[synthetic_image] No input path provided – generating synthetic ball-on-table image.")
    return generate_ball_on_table()
