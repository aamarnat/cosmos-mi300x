import numpy as np
from PIL import Image, ImageDraw


def generate_synthetic_ball_image(width=640, height=480) -> Image.Image:
    img = Image.new("RGB", (width, height), color=(135, 180, 210))  # sky-blue background
    draw = ImageDraw.Draw(img)

    # Table surface — lower ~60% of the canvas
    table_top = int(height * 0.40)
    draw.rectangle([(0, table_top), (width, height)], fill=(139, 90, 43))

    # Ball parameters: centered horizontally, resting on the table edge
    radius = 50
    cx = width // 2
    cy = table_top  # ball sits right on the table edge (center at table_top)

    # Shadow ellipse beneath the ball on the table surface
    shadow_rx, shadow_ry = 46, 14
    shadow_cx, shadow_cy = cx, table_top + 10
    draw.ellipse(
        [
            (shadow_cx - shadow_rx, shadow_cy - shadow_ry),
            (shadow_cx + shadow_rx, shadow_cy + shadow_ry),
        ],
        fill=(100, 68, 30),
    )

    # White ball
    draw.ellipse(
        [(cx - radius, cy - radius), (cx + radius, cy + radius)],
        fill=(255, 255, 255),
    )

    return img
