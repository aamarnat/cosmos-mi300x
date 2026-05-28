"""make_test_image.py — synthesise a 1280×704 billiards-scene test image.

Produces wall gradient + wood-grain table + a red 3D ball with shadows.

Usage:  python make_test_image.py [-o DIR] [--precision fp16|bf16]
"""

import argparse, json, os, time

from PIL import Image, ImageDraw

WIDTH, HEIGHT, TABLE_Y = 1280, 704, 400
WALL_TOP = (0xC0, 0xC0, 0xC0)
WALL_MID = (0xA0, 0xA0, 0xA0)
WOOD_BASE  = (0x8B, 0x5A, 0x2B)
WOOD_LIGHT = (0xB8, 0x86, 0x5C)
WOOD_DARK  = (0x5C, 0x35, 0x10)


def _lerp(c0, c1, t):
    """Linearly interpolate two RGB tuples; *t* in [0, 1]."""
    return tuple(int(c0[i] + (c1[i] - c0[i]) * t) for i in range(3))


def _wood_colour(off):
    """Deterministic wood-grain colour for row *off* below TABLE_Y."""
    period, phase = 18, off % 18
    fade = abs(phase - 9) / 9.0
    band = (off // 18) % 3
    tgt = (WOOD_LIGHT, WOOD_DARK, WOOD_BASE)[band]
    c = _lerp(WOOD_BASE, tgt, 1.0 - fade)
    n = ((off * 37 + 13) % 9) - 4
    return tuple(max(0, min(255, v + n)) for v in c)


def draw_wall_gradient(draw):
    for y in range(TABLE_Y):
        draw.line([(0, y), (WIDTH - 1, y)],
                  fill=_lerp(WALL_TOP, WALL_MID, y / max(TABLE_Y - 1, 1)))


def draw_table_surface(draw):
    for y in range(TABLE_Y, HEIGHT):
        draw.line([(0, y), (WIDTH - 1, y)], fill=_wood_colour(y - TABLE_Y))


def draw_horizon_line(draw):
    for off in range(2):
        draw.line([(0, TABLE_Y + off), (WIDTH - 1, TABLE_Y + off)],
                  fill=(0x30, 0x20, 0x10))


def _shadow(img, cx, cy, rx, ry, alpha):
    """Alpha-composite a dark elliptical shadow onto *img* (RGB)."""
    layer = Image.new("RGBA", img.size, (0, 0, 0, 0))
    ImageDraw.Draw(layer).ellipse([(cx - rx, cy - ry), (cx + rx, cy + ry)],
                                  fill=(0, 0, 0, alpha))
    base = img.convert("RGBA")
    base.alpha_composite(layer)
    img.paste(base.convert("RGB"))


def draw_ball(draw, img, cx=580, cy=340, radius=80):
    """Render a red 3D sphere with drop shadow, contact shadow & highlight.

    1. Drop shadow — broad, semi-transparent ellipse below the ball.
    2. Contact shadow — smaller, darker ellipse at the ball base.
    3. Ball body — per-pixel radial gradient (#FF3333 → #CC0000 → #660000).
    4. Specular highlight — small white ellipse near upper-left of ball.
    """
    # 1. Drop shadow
    _shadow(img, cx + 10, cy + radius + 12,
            int(radius * 1.15), int(radius * 0.28), 80)
    # 2. Contact shadow
    _shadow(img, cx, cy + radius + 2,
            int(radius * 0.65), int(radius * 0.14), 130)

    # 3. Radial-gradient sphere
    hx, hy = cx - int(radius * 0.30), cy - int(radius * 0.30)
    LIGHT, BASE, DARK = (0xFF, 0x33, 0x33), (0xCC, 0, 0), (0x66, 0, 0)
    px, r2, hmax = img.load(), radius * radius, radius * 1.80
    for py in range(cy - radius, cy + radius + 1):
        for px_x in range(cx - radius, cx + radius + 1):
            dx, dy = px_x - cx, py - cy
            if dx * dx + dy * dy > r2:
                continue
            t = min(((px_x - hx) ** 2 + (py - hy) ** 2) ** 0.5 / hmax, 1.0)
            if t < 0.5:
                colour = _lerp(LIGHT, BASE, t / 0.5)
            else:
                colour = _lerp(BASE, DARK, (t - 0.5) / 0.5)
            px[px_x, py] = colour

    # 4. Specular highlight
    draw = ImageDraw.Draw(img)
    sr = max(int(radius * 0.18), 6)
    hox, hoy = cx - int(radius * 0.38), cy - int(radius * 0.38)
    draw.ellipse([(hox - sr, hoy - int(sr * 0.7)),
                  (hox + sr, hoy + int(sr * 0.7))], fill=(255, 255, 255))


def build_scene():
    img = Image.new("RGB", (WIDTH, HEIGHT))
    d = ImageDraw.Draw(img)
    draw_wall_gradient(d)
    draw_table_surface(d)
    draw_horizon_line(d)
    return img


def main():
    ap = argparse.ArgumentParser(description="Synthesise billiards test image")
    ap.add_argument("-o", "--output-dir", default=".", help="output directory")
    ap.add_argument("--precision", choices=["fp16", "bf16"], default="fp16",
                    help="precision tag recorded in timings.json")
    args = ap.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    img = build_scene()
    draw = ImageDraw.Draw(img)

    t_draw_ball_start = time.perf_counter()
    draw_ball(draw, img, cx=580, cy=340, radius=80)
    t_draw_ball_end = time.perf_counter()

    elapsed_draw_ball = t_draw_ball_end - t_draw_ball_start
    print(f"draw_ball: {elapsed_draw_ball:.4f}s")

    img_path = os.path.join(args.output_dir, "test_input.png")
    img.save(img_path)
    print(f"Saved {img_path}  ({img.size[0]}×{img.size[1]} px)")

    timings = {"draw_ball_seconds": round(elapsed_draw_ball, 6), "precision": args.precision}
    timings_path = os.path.join(args.output_dir, "timings.json")
    with open(timings_path, "w") as f:
        json.dump(timings, f, indent=2)
    print(f"Wrote {timings_path}")


if __name__ == "__main__":
    main()
