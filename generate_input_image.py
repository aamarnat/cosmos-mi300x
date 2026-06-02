#!/usr/bin/env python3
"""Generate a synthetic 1280x704 PNG image of a red ball on a wooden table.

Produces a visually rich scene suitable as input to the Cosmos pipeline:
- Gradient sky background with subtle noise for texture
- Wooden table surface with realistic grain patterns and color variation
- Red ball with 3-D shading, specular highlights, and soft shadow
- Output: input_image.png at exactly 1280x704 resolution

Dependencies: Pillow (PIL)
"""

import math
import os
import random

from PIL import Image, ImageDraw, ImageFilter

WIDTH = 1280
HEIGHT = 704
OUTPUT_PATH = "input_image.png"


def _lerp(a: float, b: float, t: float) -> float:
    """Linear interpolation between a and b by factor t."""
    return a + (b - a) * t


def _clamp(v: int, lo: int = 0, hi: int = 255) -> int:
    """Clamp integer v to [lo, hi]."""
    return max(lo, min(hi, v))


def draw_sky(pixels: list, rng: random.Random) -> None:
    """Draw a gradient sky with subtle per-pixel noise for texture."""
    sky_bottom = HEIGHT // 2
    top_r, top_g, top_b = 100, 160, 220       # deeper blue at top
    bot_r, bot_g, bot_b = 210, 220, 235        # pale near horizon

    for y in range(sky_bottom):
        t = y / max(sky_bottom - 1, 1)
        base_r = int(_lerp(top_r, bot_r, t))
        base_g = int(_lerp(top_g, bot_g, t))
        base_b = int(_lerp(top_b, bot_b, t))
        for x in range(WIDTH):
            noise = rng.randint(-3, 3)
            pixels[x, y] = (
                _clamp(base_r + noise),
                _clamp(base_g + noise),
                _clamp(base_b + noise),
            )


def draw_back_wall(pixels: list, rng: random.Random) -> None:
    """Draw a subtle back wall / wainscoting strip above the table edge."""
    wall_top = HEIGHT // 2 - 40
    wall_bottom = HEIGHT // 2
    base_r, base_g, base_b = 190, 180, 165  # warm beige

    for y in range(wall_top, wall_bottom):
        t = (y - wall_top) / max(wall_bottom - wall_top - 1, 1)
        # Slight darkening toward bottom
        darken = int(15 * t)
        for x in range(WIDTH):
            noise = rng.randint(-2, 2)
            pixels[x, y] = (
                _clamp(base_r - darken + noise),
                _clamp(base_g - darken + noise),
                _clamp(base_b - darken + noise),
            )


def draw_table_surface(pixels: list, rng: random.Random) -> None:
    """Draw a wooden table with realistic grain, knots, and color variation.

    Uses layered noise and sinusoidal grain patterns to create a convincing
    wood texture that produces meaningful PNG entropy (larger file size).
    """
    table_top_y = HEIGHT // 2
    # Base wood color palette
    base_r, base_g, base_b = 145, 95, 50

    # Pre-compute a few grain "wave" parameters for organic look
    grain_waves = []
    for _ in range(6):
        grain_waves.append({
            "freq": rng.uniform(0.005, 0.03),
            "amp": rng.uniform(4, 12),
            "phase": rng.uniform(0, 2 * math.pi),
            "y_freq": rng.uniform(0.01, 0.05),
        })

    # Pre-compute a few "knot" positions
    knots = []
    for _ in range(5):
        knots.append({
            "cx": rng.randint(100, WIDTH - 100),
            "cy": rng.randint(table_top_y + 30, HEIGHT - 30),
            "r": rng.randint(15, 35),
            "intensity": rng.randint(15, 30),
        })

    for y in range(table_top_y, HEIGHT):
        # Depth gradient: darken further from edge
        depth_t = (y - table_top_y) / max(HEIGHT - table_top_y - 1, 1)
        depth_darken = int(35 * depth_t)

        for x in range(WIDTH):
            # Start with base color + depth
            r = base_r - depth_darken
            g = base_g - depth_darken
            b = base_b - depth_darken

            # Layered grain waves
            grain_val = 0.0
            for gw in grain_waves:
                grain_val += gw["amp"] * math.sin(
                    gw["freq"] * x + gw["y_freq"] * y + gw["phase"]
                )
            grain_int = int(grain_val)
            r += grain_int
            g += grain_int // 2
            b += grain_int // 3

            # Knot influence
            for knot in knots:
                dx = x - knot["cx"]
                dy = y - knot["cy"]
                dist = math.sqrt(dx * dx + dy * dy)
                if dist < knot["r"] * 2:
                    # Ring pattern around knot
                    ring = math.sin(dist * 0.3) * knot["intensity"]
                    falloff = max(0.0, 1.0 - dist / (knot["r"] * 2))
                    influence = int(ring * falloff)
                    r -= abs(influence)
                    g -= abs(influence) // 2
                    b -= abs(influence) // 3

            # Per-pixel noise for texture
            noise = rng.randint(-4, 4)
            r += noise
            g += noise
            b += noise

            pixels[x, y] = (_clamp(r), _clamp(g), _clamp(b))

    # Table edge highlight: a bright strip right at the edge
    for x in range(WIDTH):
        for dy in range(3):
            yr = table_top_y + dy
            old = pixels[x, yr]
            pixels[x, yr] = (
                _clamp(old[0] + 40 - dy * 12),
                _clamp(old[1] + 30 - dy * 10),
                _clamp(old[2] + 15 - dy * 5),
            )


def draw_shadow(image: Image.Image, ball_cx: int, ball_cy: int,
                ball_radius: int) -> Image.Image:
    """Render a soft elliptical shadow beneath the ball via compositing."""
    shadow = Image.new("RGBA", (WIDTH, HEIGHT), (0, 0, 0, 0))
    sd = ImageDraw.Draw(shadow)

    # Shadow is offset slightly right and positioned at ball base
    sx = ball_cx + 6
    sy = ball_cy + ball_radius - 2
    srx = int(ball_radius * 1.4)
    sry = int(ball_radius * 0.38)

    # Draw concentric ellipses for gradient falloff
    steps = 8
    for i in range(steps):
        t = i / max(steps - 1, 1)
        alpha = int(_lerp(110, 20, t))
        expand = int(t * 12)
        sd.ellipse(
            [sx - srx - expand, sy - sry - expand // 2,
             sx + srx + expand, sy + sry + expand // 2],
            fill=(0, 0, 0, alpha),
        )

    shadow = shadow.filter(ImageFilter.GaussianBlur(radius=14))

    image = image.convert("RGBA")
    return Image.alpha_composite(image, shadow)


def draw_ball(pixels: list, cx: int, cy: int, radius: int,
              rng: random.Random) -> None:
    """Draw a red ball with per-pixel Phong-style shading and highlights.

    Uses a simple lighting model:
    - Diffuse shading based on surface normal vs light direction
    - Specular highlight for glossy reflection
    - Subtle color noise for realism
    """
    # Light direction (normalized) — upper-left
    lx, ly, lz = -0.4, -0.5, 0.76
    norm = math.sqrt(lx * lx + ly * ly + lz * lz)
    lx /= norm
    ly /= norm
    lz /= norm

    ball_color = (200, 32, 32)
    r2 = radius * radius

    for dy in range(-radius - 1, radius + 2):
        for dx in range(-radius - 1, radius + 2):
            dist2 = dx * dx + dy * dy
            if dist2 > r2:
                continue

            px = cx + dx
            py = cy + dy
            if px < 0 or px >= WIDTH or py < 0 or py >= HEIGHT:
                continue

            # Surface normal of sphere
            nz = math.sqrt(max(0, r2 - dist2)) / radius
            nx = dx / radius
            ny = dy / radius

            # Diffuse: N · L
            diffuse = max(0.0, nx * lx + ny * ly + nz * lz)
            # Boost diffuse slightly for vibrancy
            diffuse = 0.25 + 0.75 * diffuse

            # Specular: reflection dot view (view along z)
            # R = 2(N·L)N - L; spec = (R·V)^n
            ndotl = nx * lx + ny * ly + nz * lz
            rx_r = 2 * ndotl * nx - lx
            ry_r = 2 * ndotl * ny - ly
            rz_r = 2 * ndotl * nz - lz
            spec = max(0.0, rz_r) ** 40  # tight highlight

            # Compose final color
            noise = rng.randint(-3, 3)
            r = _clamp(int(ball_color[0] * diffuse + 255 * spec * 0.7) + noise)
            g = _clamp(int(ball_color[1] * diffuse + 255 * spec * 0.7) + noise)
            b = _clamp(int(ball_color[2] * diffuse + 255 * spec * 0.7) + noise)

            # Edge darkening for rim effect
            edge_factor = 1.0 - nz
            edge_darken = int(40 * edge_factor * edge_factor)
            r = _clamp(r - edge_darken)
            g = _clamp(g - edge_darken)
            b = _clamp(b - edge_darken)

            pixels[px, py] = (r, g, b)

    # Add a crisp white specular dot for gloss
    hl_cx = cx - radius // 3
    hl_cy = cy - radius // 3
    hl_r = radius // 7
    for dy in range(-hl_r, hl_r + 1):
        for dx in range(-hl_r, hl_r + 1):
            if dx * dx + dy * dy <= hl_r * hl_r:
                px = hl_cx + dx
                py = hl_cy + dy
                if 0 <= px < WIDTH and 0 <= py < HEIGHT:
                    t = 1.0 - math.sqrt(dx * dx + dy * dy) / hl_r
                    brightness = int(200 * t)
                    old = pixels[px, py]
                    pixels[px, py] = (
                        _clamp(old[0] + brightness),
                        _clamp(old[1] + brightness),
                        _clamp(old[2] + brightness),
                    )


def main() -> None:
    """Generate the scene and save to PNG."""
    rng = random.Random(42)  # deterministic for reproducibility

    image = Image.new("RGB", (WIDTH, HEIGHT), (200, 215, 235))
    pixels = image.load()

    # 1. Sky gradient with noise
    draw_sky(pixels, rng)

    # 2. Back wall strip for depth
    draw_back_wall(pixels, rng)

    # 3. Wooden table with rich grain texture
    draw_table_surface(pixels, rng)

    # 4. Ball placement — sitting on the table surface
    ball_radius = 64
    ball_cx = WIDTH // 2
    table_top_y = HEIGHT // 2
    ball_cy = table_top_y - ball_radius + 4  # resting on surface

    # 5. Shadow (needs compositing via RGBA layer)
    image = draw_shadow(image, ball_cx, ball_cy, ball_radius)

    # Reload pixel access after compositing
    image = image.convert("RGB")
    pixels = image.load()

    # 6. Ball with Phong shading
    draw_ball(pixels, ball_cx, ball_cy, ball_radius, rng)

    # 7. Save
    image.save(OUTPUT_PATH, format="PNG")

    file_size = os.path.getsize(OUTPUT_PATH)
    print(f"Saved {OUTPUT_PATH} ({WIDTH}x{HEIGHT}) — {file_size} bytes")


if __name__ == "__main__":
    main()
