"""make_test_image.py — synthesise a simple billiards-scene test image.

Produces a 1280×704 RGB image with:
  - a vertical grey gradient background (wall)
  - a wood-grain table surface from y=400 downward
  - a thin horizon line where wall meets table

Usage:
    python make_test_image.py
Output:
    test_input.png  (in the current working directory)
"""

from PIL import Image, ImageDraw

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

WIDTH = 1280
HEIGHT = 704
TABLE_Y = 400          # y-coordinate where table surface begins
HORIZON_THICKNESS = 2  # px — dark edge between wall and table

# Wall gradient: top colour → mid colour (both grey)
WALL_TOP_COLOUR = (0xC0, 0xC0, 0xC0)   # #C0C0C0 — light grey
WALL_MID_COLOUR = (0xA0, 0xA0, 0xA0)   # #A0A0A0 — slightly darker grey

# Table wood-grain palette
WOOD_BASE  = (0x8B, 0x5A, 0x2B)   # #8B5A2B — mid brown
WOOD_LIGHT = (0xB8, 0x86, 0x5C)   # lighter streak
WOOD_DARK  = (0x5C, 0x35, 0x10)   # darker streak

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _lerp_colour(c0: tuple, c1: tuple, t: float) -> tuple:
    """Linear interpolation between two RGB tuples; t in [0, 1]."""
    return tuple(int(c0[i] + (c1[i] - c0[i]) * t) for i in range(3))


def _wood_row_colour(row_offset: int) -> tuple:
    """Return an RGB colour for one horizontal row of wood grain.

    Uses a simple periodic function of *row_offset* (distance from TABLE_Y)
    to select between base, lighter, and darker brown shades.
    """
    # Period of the grain pattern (px)
    period = 18
    phase = row_offset % period
    # Fade factor within the period: 0 → 1 → 0
    fade = abs(phase - period / 2) / (period / 2)  # 0.0 … 1.0

    # Alternate between light-streak and dark-streak bands
    band = (row_offset // period) % 3
    if band == 0:
        target = WOOD_LIGHT
    elif band == 1:
        target = WOOD_DARK
    else:
        target = WOOD_BASE

    colour = _lerp_colour(WOOD_BASE, target, 1.0 - fade)
    # Add a tiny per-row noise tweak for a less mechanical look
    noise = ((row_offset * 37 + 13) % 9) - 4  # deterministic, range −4…+4
    return tuple(max(0, min(255, c + noise)) for c in colour)


# ---------------------------------------------------------------------------
# Drawing routines
# ---------------------------------------------------------------------------

def draw_wall_gradient(draw: ImageDraw.ImageDraw) -> None:
    """Fill the wall area (y = 0 … TABLE_Y-1) with a vertical gradient."""
    for y in range(TABLE_Y):
        t = y / max(TABLE_Y - 1, 1)   # 0.0 at top, 1.0 at TABLE_Y
        colour = _lerp_colour(WALL_TOP_COLOUR, WALL_MID_COLOUR, t)
        draw.line([(0, y), (WIDTH - 1, y)], fill=colour)


def draw_table_surface(draw: ImageDraw.ImageDraw) -> None:
    """Fill the table area (y = TABLE_Y … HEIGHT-1) with wood grain."""
    for y in range(TABLE_Y, HEIGHT):
        colour = _wood_row_colour(y - TABLE_Y)
        draw.line([(0, y), (WIDTH - 1, y)], fill=colour)


def draw_horizon_line(draw: ImageDraw.ImageDraw) -> None:
    """Draw a thin dark dividing line between wall and table."""
    shadow = (0x30, 0x20, 0x10)  # very dark brown/grey
    for offset in range(HORIZON_THICKNESS):
        y = TABLE_Y + offset
        draw.line([(0, y), (WIDTH - 1, y)], fill=shadow)


def _draw_shadow_ellipse(img: Image.Image, cx: int, cy: int,
                         rx: int, ry: int, alpha: int) -> None:
    """Alpha-composite a dark elliptical shadow onto *img* (RGB)."""
    layer = Image.new("RGBA", img.size, (0, 0, 0, 0))
    ld = ImageDraw.Draw(layer)
    ld.ellipse(
        [(cx - rx, cy - ry), (cx + rx, cy + ry)],
        fill=(0, 0, 0, alpha),
    )
    # Paste shadow onto a copy of img treated as RGBA then convert back
    base = img.convert("RGBA")
    base.alpha_composite(layer)
    img.paste(base.convert("RGB"))


def draw_ball(draw: ImageDraw.ImageDraw, img: Image.Image,
              cx: int = 580, cy: int = 340, radius: int = 80) -> None:
    """Render a realistic red 3D sphere at (cx, cy) with radius *radius*.

    Steps
    -----
    1. Broad drop-shadow ellipse on the table below the ball.
    2. Contact-shadow ellipse right at the ball's base.
    3. Radial-gradient sphere pixels (red, highlight shifted upper-left).
    4. Specular highlight ellipse near the upper-left quadrant.
    """
    # ------------------------------------------------------------------
    # 1. Broad drop shadow
    # ------------------------------------------------------------------
    shadow_cx = cx + 10                    # cast slightly to the right
    shadow_cy = cy + radius + 12           # just below ball
    _draw_shadow_ellipse(img, shadow_cx, shadow_cy,
                         rx=int(radius * 1.15), ry=int(radius * 0.28),
                         alpha=80)

    # ------------------------------------------------------------------
    # 2. Contact shadow (smaller, darker, right at base)
    # ------------------------------------------------------------------
    _draw_shadow_ellipse(img, cx, cy + radius + 2,
                         rx=int(radius * 0.65), ry=int(radius * 0.14),
                         alpha=130)

    # ------------------------------------------------------------------
    # 3. Radial-gradient sphere
    # ------------------------------------------------------------------
    # Highlight offset: 30 % of radius toward upper-left
    hx = cx - int(radius * 0.30)
    hy = cy - int(radius * 0.30)

    BASE   = (0xCC, 0x00, 0x00)  # #CC0000
    LIGHT  = (0xFF, 0x33, 0x33)  # #FF3333
    DARK   = (0x66, 0x00, 0x00)  # #660000

    px = img.load()
    r2 = radius * radius
    for py_y in range(cy - radius, cy + radius + 1):
        for px_x in range(cx - radius, cx + radius + 1):
            dx, dy = px_x - cx, py_y - cy
            if dx * dx + dy * dy > r2:
                continue
            # Normalised distance from highlight centre → edge (0 … 1)
            hdx, hdy = px_x - hx, py_y - hy
            h_dist = (hdx * hdx + hdy * hdy) ** 0.5
            h_max  = radius * 1.80          # falloff scale
            t = min(h_dist / h_max, 1.0)   # 0 = highlight, 1 = far edge

            if t < 0.5:
                # Inner zone: LIGHT → BASE
                colour = _lerp_colour(LIGHT, BASE, t / 0.5)
            else:
                # Outer zone: BASE → DARK
                colour = _lerp_colour(BASE, DARK, (t - 0.5) / 0.5)

            px[px_x, py_y] = colour

    # ------------------------------------------------------------------
    # 4. Specular highlight
    # ------------------------------------------------------------------
    # Refresh draw handle (pixel writes bypassed ImageDraw's cache)
    draw = ImageDraw.Draw(img)
    sr = max(int(radius * 0.18), 6)        # highlight semi-radius
    hox, hoy = cx - int(radius * 0.38), cy - int(radius * 0.38)
    draw.ellipse(
        [(hox - sr, hoy - int(sr * 0.7)), (hox + sr, hoy + int(sr * 0.7))],
        fill=(255, 255, 255),
    )


def build_scene() -> Image.Image:
    """Compose wall + table layers and return the resulting Image."""
    img = Image.new("RGB", (WIDTH, HEIGHT))
    draw = ImageDraw.Draw(img)

    draw_wall_gradient(draw)
    draw_table_surface(draw)
    draw_horizon_line(draw)

    return img


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    img = build_scene()

    # ------------------------------------------------------------------
    # Ball: realistic red sphere on the table
    # ------------------------------------------------------------------
    draw = ImageDraw.Draw(img)
    draw_ball(draw, img, cx=580, cy=340, radius=80)

    out_path = "test_input.png"
    img.save(out_path)
    w, h = img.size
    print(f"Saved {out_path}  ({w}×{h} px)")


if __name__ == "__main__":
    main()
