"""
generate_input_image.py

Generates a photorealistic synthetic image of a ball on a table using only
Python stdlib + Pillow. Outputs: input_ball_on_table.png (1280x704 RGB).
"""

import math
from PIL import Image, ImageDraw, ImageFilter


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

WIDTH, HEIGHT = 1280, 704
HORIZON_Y = int(HEIGHT * 0.55)   # ~386 px – divides bg from table surface

# Ball
BALL_RADIUS = 72
BALL_CX = WIDTH // 2 + 30        # slightly right of centre for interest
BALL_CY = HORIZON_Y + BALL_RADIUS  # ball sits on the table surface

# Highlight offset from ball centre (upper-left quadrant)
HL_OFFSET_X = -BALL_RADIUS * 0.35
HL_OFFSET_Y = -BALL_RADIUS * 0.40

# Plank texture
PLANK_SPACING = 35   # px between horizontal grain lines
PLANK_DARK = (110, 68, 28)

# Colours
SKY_TOP    = (160, 175, 190)
SKY_BOTTOM = (130, 140, 155)

TABLE_BASE    = (139, 90, 43)

BALL_HIGHLIGHT  = (255, 210, 160)   # warm white-ish highlight
BALL_MID        = (220,  60,  20)   # vivid red-orange mid-tone
BALL_SHADOW     = (100,  15,   3)   # very dark shadow side

SHADOW_COLOR    = (20, 10, 5)       # drop-shadow base (RGBA alpha set separately)
AO_COLOR        = (10,  5,  2)      # ambient occlusion – even darker


# ---------------------------------------------------------------------------
# Helper: linear interpolate between two RGB tuples
# ---------------------------------------------------------------------------

def lerp_rgb(c1, c2, t):
    """Linearly interpolate between c1 and c2 by factor t in [0,1]."""
    t = max(0.0, min(1.0, t))
    return (
        int(c1[0] + (c2[0] - c1[0]) * t),
        int(c1[1] + (c2[1] - c1[1]) * t),
        int(c1[2] + (c2[2] - c1[2]) * t),
    )


# ---------------------------------------------------------------------------
# 1. Background gradient (upper half)
# ---------------------------------------------------------------------------

def draw_background(img: Image.Image) -> None:
    """Vertical gradient from SKY_TOP to SKY_BOTTOM across the upper region."""
    pixels = img.load()
    for y in range(HORIZON_Y):
        t = y / max(HORIZON_Y - 1, 1)
        colour = lerp_rgb(SKY_TOP, SKY_BOTTOM, t)
        for x in range(WIDTH):
            pixels[x, y] = colour


# ---------------------------------------------------------------------------
# 2. Table surface with plank texture (lower half)
# ---------------------------------------------------------------------------

def draw_table(img: Image.Image) -> None:
    """Fill the table region and overlay horizontal plank lines + vertical grain."""
    draw = ImageDraw.Draw(img)

    # Solid base fill for table region
    draw.rectangle([0, HORIZON_Y, WIDTH - 1, HEIGHT - 1], fill=TABLE_BASE)

    # Subtle depth gradient: slightly darker near horizon, lighter toward front
    pixels = img.load()
    table_h = HEIGHT - HORIZON_Y
    for y in range(HORIZON_Y, HEIGHT):
        rel = (y - HORIZON_Y) / max(table_h - 1, 1)
        # go slightly darker at horizon (t=0) and a touch lighter at front (t=1)
        shade = lerp_rgb((118, 75, 35), (150, 98, 50), rel)
        for x in range(WIDTH):
            pixels[x, y] = shade

    # Horizontal plank lines
    y = HORIZON_Y + PLANK_SPACING
    plank_idx = 0
    while y < HEIGHT:
        # Alternate between two slightly different dark shades for realism
        dark = (PLANK_DARK[0] - plank_idx % 3 * 3,
                PLANK_DARK[1] - plank_idx % 3 * 2,
                PLANK_DARK[2] - plank_idx % 3)
        draw.line([(0, y), (WIDTH - 1, y)], fill=dark, width=1)
        if y + 1 < HEIGHT:
            draw.line([(0, y + 1), (WIDTH - 1, y + 1)],
                      fill=(dark[0] + 8, dark[1] + 6, dark[2] + 4), width=1)
        y += PLANK_SPACING
        plank_idx += 1

    # Very subtle vertical grain: thin semi-transparent lines every ~12px
    grain_layer = Image.new("RGBA", (WIDTH, HEIGHT), (0, 0, 0, 0))
    grain_draw  = ImageDraw.Draw(grain_layer)
    x = 0
    grain_idx = 0
    while x < WIDTH:
        alpha = 8 + (grain_idx % 5) * 2   # 8–16 alpha – barely visible
        grain_draw.line([(x, HORIZON_Y), (x, HEIGHT - 1)],
                        fill=(90, 55, 20, alpha), width=1)
        x += 12 + grain_idx % 4
        grain_idx += 1

    # Composite grain onto main image (only the table region matters)
    img_rgba = img.convert("RGBA")
    img_rgba = Image.alpha_composite(img_rgba, grain_layer)
    img.paste(img_rgba.convert("RGB"))


# ---------------------------------------------------------------------------
# 3 & 4. Drop shadow + ambient occlusion (drawn on an RGBA overlay)
# ---------------------------------------------------------------------------

def draw_shadows(img: Image.Image) -> None:
    """
    Render soft drop shadow (wide ellipse) and ambient occlusion (small
    dark ellipse at contact point) using layered RGBA compositing.
    """
    shadow_layer = Image.new("RGBA", (WIDTH, HEIGHT), (0, 0, 0, 0))
    draw = ImageDraw.Draw(shadow_layer)

    # Drop shadow ellipse dimensions
    sh_rx = int(BALL_RADIUS * 1.35)   # wider than ball
    sh_ry = int(BALL_RADIUS * 0.32)   # vertically compressed

    # Centre of shadow (ball contact point on table)
    sh_cx = BALL_CX
    sh_cy = BALL_CY + 2               # just at or below ball bottom

    # Draw several concentric ellipses from outermost (faint) to innermost (darker)
    # to create a soft falloff without requiring scipy / numpy
    num_rings = 14
    for i in range(num_rings, 0, -1):
        scale = i / num_rings
        rx = int(sh_rx * scale)
        ry = int(sh_ry * scale)
        # Outer rings: low alpha; inner rings: higher alpha
        alpha = int(20 + (num_rings - i) * 9)   # 20 → 137 across rings
        colour = (*SHADOW_COLOR, alpha)
        draw.ellipse(
            [sh_cx - rx, sh_cy - ry, sh_cx + rx, sh_cy + ry],
            fill=colour,
        )

    # Ambient occlusion – small, very dark ellipse at contact point
    ao_rx = int(BALL_RADIUS * 0.70)
    ao_ry = int(BALL_RADIUS * 0.14)
    num_ao = 8
    for i in range(num_ao, 0, -1):
        scale = i / num_ao
        rx = int(ao_rx * scale)
        ry = int(ao_ry * scale)
        alpha = int(30 + (num_ao - i) * 18)   # 30 → 156 across rings
        colour = (*AO_COLOR, alpha)
        draw.ellipse(
            [sh_cx - rx, sh_cy - ry, sh_cx + rx, sh_cy + ry],
            fill=colour,
        )

    # Optional: light Gaussian blur on the shadow layer for even softer edges
    shadow_layer = shadow_layer.filter(ImageFilter.GaussianBlur(radius=6))

    # Alpha-composite the shadow layer onto the main image
    img_rgba = img.convert("RGBA")
    img_rgba = Image.alpha_composite(img_rgba, shadow_layer)
    img.paste(img_rgba.convert("RGB"))


# ---------------------------------------------------------------------------
# 5. Ball with radial gradient shading (pixel-by-pixel within bounding box)
# ---------------------------------------------------------------------------

def draw_ball(img: Image.Image) -> None:
    """
    Render a sphere with:
      - bright highlight near top-left
      - vivid mid-tone base
      - dark shadow on bottom-right
    using a distance-based interpolation across the ball's pixel region.
    """
    pixels = img.load()

    cx, cy = BALL_CX, BALL_CY
    r = BALL_RADIUS

    # Highlight centre (in image coords)
    hl_x = cx + HL_OFFSET_X
    hl_y = cy + HL_OFFSET_Y

    # Shadow centre (opposite side)
    sh_x = cx - HL_OFFSET_X * 0.8
    sh_y = cy - HL_OFFSET_Y * 0.8

    # Bounding box for iteration (clipped to image)
    x0 = max(0, cx - r - 1)
    x1 = min(WIDTH  - 1, cx + r + 1)
    y0 = max(0, cy - r - 1)
    y1 = min(HEIGHT - 1, cy + r + 1)

    for py in range(y0, y1 + 1):
        for px in range(x0, x1 + 1):
            dx = px - cx
            dy = py - cy
            dist2 = dx * dx + dy * dy

            if dist2 > r * r:
                continue   # outside the circle

            # -- distance from highlight centre (normalised 0..1) --
            dhx = px - hl_x
            dhy = py - hl_y
            dist_hl = math.sqrt(dhx * dhx + dhy * dhy)
            # Normalise: at the highlight centre dist=0 → t=0 (pure highlight)
            #            at the ball edge from highlight ≈ 2r → t=1
            t_hl = min(dist_hl / (r * 1.8), 1.0)

            # -- distance from shadow centre (normalised 0..1) --
            dsx = px - sh_x
            dsy = py - sh_y
            dist_sh = math.sqrt(dsx * dsx + dsy * dsy)
            t_sh = min(dist_sh / (r * 1.6), 1.0)

            # Blend: highlight → mid depending on t_hl
            col = lerp_rgb(BALL_HIGHLIGHT, BALL_MID, t_hl)

            # Then darken toward shadow side depending on t_sh
            # (t_sh close to 1 means we're near the shadow centre)
            shadow_factor = max(0.0, 1.0 - t_sh)   # 1 near shadow, 0 far away
            col = lerp_rgb(col, BALL_SHADOW, shadow_factor * 0.85)

            # Soft rim darkening at the very edge of the ball
            norm_dist = math.sqrt(dist2) / r   # 0..1
            rim = max(0.0, norm_dist - 0.78) / 0.22   # ramps 0→1 from 78%..100%
            col = lerp_rgb(col, BALL_SHADOW, rim * 0.55)

            pixels[px, py] = col

    # Draw a crisp anti-aliased-ish outline by blending the edge pixels
    # (simple 1px border blend with background – already handled by rim above)

    # Add a small specular highlight dot (pure bright spot)
    spec_x = int(hl_x + BALL_RADIUS * 0.08)
    spec_y = int(hl_y + BALL_RADIUS * 0.05)
    spec_r = max(4, BALL_RADIUS // 9)

    spec_layer = Image.new("RGBA", (WIDTH, HEIGHT), (0, 0, 0, 0))
    spec_draw  = ImageDraw.Draw(spec_layer)
    for ring in range(spec_r, 0, -1):
        alpha = int(255 * (1 - (ring / spec_r) ** 0.7))
        spec_draw.ellipse(
            [spec_x - ring, spec_y - ring, spec_x + ring, spec_y + ring],
            fill=(255, 252, 240, alpha),
        )
    spec_layer = spec_layer.filter(ImageFilter.GaussianBlur(radius=1.5))

    img_rgba = img.convert("RGBA")
    img_rgba = Image.alpha_composite(img_rgba, spec_layer)
    img.paste(img_rgba.convert("RGB"))


# ---------------------------------------------------------------------------
# 6. Validate saved image
# ---------------------------------------------------------------------------

def validate_image(path: str) -> None:
    """Open the PNG, assert correct dimensions and mode, then report OK."""
    with Image.open(path) as check:
        w, h = check.size
        assert w == WIDTH  and h == HEIGHT, \
            f"Dimension mismatch: expected {WIDTH}x{HEIGHT}, got {w}x{h}"
        assert check.mode == "RGB", \
            f"Mode mismatch: expected RGB, got {check.mode}"
    print(f"Input image OK: {path} ({w}x{h})")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    output_path = "input_ball_on_table.png"

    print("Creating canvas …")
    img = Image.new("RGB", (WIDTH, HEIGHT), (0, 0, 0))

    print("Drawing background gradient …")
    draw_background(img)

    print("Drawing table surface with plank texture …")
    draw_table(img)

    print("Drawing drop shadow and ambient occlusion …")
    draw_shadows(img)

    print("Drawing ball with radial shading …")
    draw_ball(img)

    print(f"Saving → {output_path}")
    img.save(output_path, "PNG")

    validate_image(output_path)


if __name__ == "__main__":
    main()
