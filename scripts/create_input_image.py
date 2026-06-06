"""
create_input_image.py

Procedurally generates a synthetic 1024×576 PNG image of a ball resting on a
table surface and saves it to /workspace/output/input_ball_on_table.png.

Scene components:
  1. Gradient background  – soft sky-blue gradient (top) fading to a warm
                            off-white wall colour (bottom).
  2. Table surface        – a flat rectangle occupying roughly the lower
                            third of the image, coloured in a neutral wood
                            tone.
  3. Drop shadow          – a soft, semi-transparent ellipse beneath the
                            ball to ground it on the table.
  4. Ball                 – a red sphere rendered with radial shading:
                            a lighter highlight toward the upper-left and a
                            darker shadow toward the lower-right, giving the
                            illusion of a 3-D sphere under directional light.

No external assets are used – everything is drawn procedurally with
PIL/Pillow's ImageDraw and manual pixel manipulation.
"""

import os
import math
from PIL import Image, ImageDraw, ImageFilter

# ---------------------------------------------------------------------------
# Canvas dimensions
# ---------------------------------------------------------------------------
WIDTH  = 1024
HEIGHT = 576

# Output path
OUTPUT_DIR  = "/workspace/output"
OUTPUT_PATH = os.path.join(OUTPUT_DIR, "input_ball_on_table.png")

# ---------------------------------------------------------------------------
# Helper: linear interpolation between two values
# ---------------------------------------------------------------------------
def lerp(a: float, b: float, t: float) -> float:
    """Return a value linearly interpolated between a and b by factor t ∈ [0,1]."""
    return a + (b - a) * t


# ---------------------------------------------------------------------------
# Helper: clamp an integer to [0, 255]
# ---------------------------------------------------------------------------
def clamp(v: float) -> int:
    return max(0, min(255, int(v)))


# ---------------------------------------------------------------------------
# 1. Background gradient
#    Top colour  : soft sky blue  (135, 190, 230)
#    Bottom colour: warm off-white / wall (220, 210, 195)
# ---------------------------------------------------------------------------
def draw_background(img: Image.Image) -> None:
    """Fill the image with a vertical linear gradient from sky blue to warm wall."""
    pixels = img.load()

    top_colour    = (135, 190, 230)   # sky blue
    bottom_colour = (220, 210, 195)   # warm off-white wall

    for y in range(HEIGHT):
        t = y / (HEIGHT - 1)          # 0.0 at top, 1.0 at bottom
        r = clamp(lerp(top_colour[0], bottom_colour[0], t))
        g = clamp(lerp(top_colour[1], bottom_colour[1], t))
        b = clamp(lerp(top_colour[2], bottom_colour[2], t))
        for x in range(WIDTH):
            pixels[x, y] = (r, g, b, 255)


# ---------------------------------------------------------------------------
# 2. Table surface
#    Occupies roughly the lower third of the image.
#    A simple filled rectangle in a neutral wood-like colour with a slightly
#    darker front-face strip to suggest depth.
# ---------------------------------------------------------------------------
TABLE_TOP_Y = int(HEIGHT * 2 / 3)   # y-coordinate of the table top edge

def draw_table(draw: ImageDraw.ImageDraw) -> None:
    """Draw a flat table surface occupying the lower third of the canvas."""

    table_colour      = (180, 140, 100)   # warm wood tone for the top surface
    table_edge_colour = (140, 105,  70)   # darker tone for the front-face strip

    # Table top surface (main rectangle)
    draw.rectangle(
        [0, TABLE_TOP_Y, WIDTH - 1, HEIGHT - 1],
        fill=table_colour
    )

    # Front edge strip (thin darker band along the table top edge)
    edge_height = 18
    draw.rectangle(
        [0, TABLE_TOP_Y, WIDTH - 1, TABLE_TOP_Y + edge_height],
        fill=table_edge_colour
    )

    # Subtle highlight line at the very top of the table surface
    highlight_colour = (210, 175, 135)
    draw.line(
        [(0, TABLE_TOP_Y), (WIDTH - 1, TABLE_TOP_Y)],
        fill=highlight_colour,
        width=3
    )


# ---------------------------------------------------------------------------
# 3. Drop shadow beneath the ball
#    A blurred, semi-transparent dark ellipse to ground the ball visually.
# ---------------------------------------------------------------------------
def draw_shadow(base_img: Image.Image, ball_cx: int, ball_cy: int,
                ball_radius: int) -> None:
    """
    Composite a soft drop shadow onto base_img.

    The shadow is painted on a separate RGBA layer, then Gaussian-blurred
    before being alpha-composited onto the base image.
    """
    # Shadow geometry: an ellipse, squashed vertically, centred just below
    # the point where the ball touches the table.
    shadow_cx     = ball_cx
    shadow_cy     = TABLE_TOP_Y + 10          # slightly below table surface
    shadow_rx     = int(ball_radius * 1.05)   # horizontal radius
    shadow_ry     = int(ball_radius * 0.28)   # vertical radius (flat ellipse)

    shadow_layer = Image.new("RGBA", (WIDTH, HEIGHT), (0, 0, 0, 0))
    sdraw = ImageDraw.Draw(shadow_layer)

    sdraw.ellipse(
        [
            shadow_cx - shadow_rx, shadow_cy - shadow_ry,
            shadow_cx + shadow_rx, shadow_cy + shadow_ry,
        ],
        fill=(30, 20, 10, 140)   # dark brown, semi-transparent
    )

    # Blur the shadow so it has soft edges
    shadow_layer = shadow_layer.filter(ImageFilter.GaussianBlur(radius=12))

    # Composite onto the base image
    base_img.alpha_composite(shadow_layer)


# ---------------------------------------------------------------------------
# 4. Ball with radial shading
#    The ball is rendered pixel-by-pixel on a separate RGBA layer.
#    Each pixel inside the ball circle is coloured according to:
#      - Its distance from a highlight point (upper-left offset)
#      - Its distance from the ball centre (for overall sphere shading)
#    This produces a convincing 3-D sphere appearance.
# ---------------------------------------------------------------------------
BALL_BASE_COLOUR = (200,  30,  30)   # rich red
BALL_HIGHLIGHT   = (255, 220, 210)   # near-white pinkish highlight
BALL_SHADOW      = ( 60,   5,   5)   # very dark red shadow

def draw_ball(base_img: Image.Image, cx: int, cy: int, radius: int) -> None:
    """
    Draw a radially-shaded sphere centred at (cx, cy) with the given radius.

    Shading model
    -------------
    We define a highlight centre at roughly (-0.35r, -0.40r) relative to the
    ball centre (upper-left quadrant).  For each pixel inside the ball:

      • Compute normalised distance from the highlight centre (d_h ∈ [0, 1]).
      • Mix between BALL_HIGHLIGHT (d_h = 0) and BALL_BASE_COLOUR (d_h = 0.5)
        and BALL_SHADOW (d_h = 1.0) using a smooth quadratic curve.
      • Apply an additional rim-darkening factor based on the pixel's distance
        from the ball centre so the edge of the sphere falls into shadow.
    """
    # Highlight position (offset from ball centre, in pixels)
    hl_offset_x = int(-radius * 0.35)
    hl_offset_y = int(-radius * 0.40)
    hl_x = cx + hl_offset_x
    hl_y = cy + hl_offset_y

    # Maximum possible distance from the highlight centre inside the ball
    # (used for normalisation).
    max_hl_dist = radius * 1.8   # generous max so colours spread nicely

    ball_layer = Image.new("RGBA", (WIDTH, HEIGHT), (0, 0, 0, 0))
    pix = ball_layer.load()

    r2 = radius * radius  # pre-compute for fast inside-circle test

    # Iterate over the bounding box of the ball
    for y in range(cy - radius - 1, cy + radius + 2):
        if y < 0 or y >= HEIGHT:
            continue
        dy = y - cy
        for x in range(cx - radius - 1, cx + radius + 2):
            if x < 0 or x >= WIDTH:
                continue
            dx = x - cx

            # --- Inside-circle test (with 0.5-pixel anti-aliasing) ----------
            dist_sq  = dx * dx + dy * dy
            dist     = math.sqrt(dist_sq)
            if dist > radius + 0.5:
                continue   # outside the ball entirely

            # Alpha for anti-aliasing at the very edge
            if dist > radius - 0.5:
                alpha = int(255 * (radius + 0.5 - dist))
            else:
                alpha = 255

            # --- Highlight distance (normalised) ----------------------------
            hdx      = x - hl_x
            hdy      = y - hl_y
            hl_dist  = math.sqrt(hdx * hdx + hdy * hdy)
            t_hl     = min(hl_dist / max_hl_dist, 1.0)   # 0 → highlight, 1 → shadow

            # --- Rim darkening (sphere curvature shading) -------------------
            # Pixels near the edge (dist ≈ radius) should be darker.
            rim_t    = (dist / radius) ** 2.2   # 0 at centre, 1 at edge

            # --- Colour mix -------------------------------------------------
            # Phase 1: highlight → base colour (t_hl from 0 → 0.55)
            # Phase 2: base colour → shadow   (t_hl from 0.55 → 1.0)
            if t_hl < 0.55:
                t2 = t_hl / 0.55          # 0 → 1 across phase 1
                cr = lerp(BALL_HIGHLIGHT[0], BALL_BASE_COLOUR[0], t2)
                cg = lerp(BALL_HIGHLIGHT[1], BALL_BASE_COLOUR[1], t2)
                cb = lerp(BALL_HIGHLIGHT[2], BALL_BASE_COLOUR[2], t2)
            else:
                t2 = (t_hl - 0.55) / 0.45   # 0 → 1 across phase 2
                # Use a squared curve for a sharper fall-off into shadow
                t2 = t2 * t2
                cr = lerp(BALL_BASE_COLOUR[0], BALL_SHADOW[0], t2)
                cg = lerp(BALL_BASE_COLOUR[1], BALL_SHADOW[1], t2)
                cb = lerp(BALL_BASE_COLOUR[2], BALL_SHADOW[2], t2)

            # Apply rim darkening (blend toward shadow colour)
            cr = lerp(cr, BALL_SHADOW[0], rim_t * 0.65)
            cg = lerp(cg, BALL_SHADOW[1], rim_t * 0.65)
            cb = lerp(cb, BALL_SHADOW[2], rim_t * 0.65)

            pix[x, y] = (clamp(cr), clamp(cg), clamp(cb), alpha)

    # Composite the ball layer onto the base image
    base_img.alpha_composite(ball_layer)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main() -> None:
    # Ensure output directory exists
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    # Create a blank RGBA canvas (we use RGBA throughout so we can
    # alpha-composite each layer cleanly).
    img = Image.new("RGBA", (WIDTH, HEIGHT), (0, 0, 0, 255))

    # --- Layer 1: gradient background -----------------------------------
    draw_background(img)

    # --- Layer 2: table surface -----------------------------------------
    draw = ImageDraw.Draw(img)
    draw_table(draw)

    # --- Ball geometry --------------------------------------------------
    # Place the ball so it sits on top of the table surface.
    # The ball centre is above the table top by exactly one radius.
    ball_radius = 90
    ball_cx     = WIDTH  // 2          # horizontally centred
    ball_cy     = TABLE_TOP_Y - ball_radius  # resting on the table top

    # --- Layer 3: drop shadow -------------------------------------------
    draw_shadow(img, ball_cx, ball_cy, ball_radius)

    # --- Layer 4: shaded ball -------------------------------------------
    draw_ball(img, ball_cx, ball_cy, ball_radius)

    # Convert to RGB before saving (PNG supports RGBA, but let's keep it
    # compatible with tools that expect 24-bit PNG).
    img_rgb = img.convert("RGB")
    img_rgb.save(OUTPUT_PATH, format="PNG")

    # Confirmation message
    w, h = img_rgb.size
    print(f"Saved input image to {OUTPUT_PATH} ({w}x{h})")


if __name__ == "__main__":
    main()
