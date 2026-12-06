"""Animate the publishing logos along the existing closed weave using FFmpeg and webpmux."""

from math import cos, exp, hypot, pi, sin, tau
from pathlib import Path
import subprocess


ASSETS = Path(__file__).resolve().parents[1] / "docs" / "assets" / "brand"
SIZE = 72
README_SIZE = 112
FPS = 16
FRAMES = 48
REFERENCE_SIZE = 320
# One closed circuit through the top, right and left lobes of the publishing art.
START = (105, 113)
CURVES = (
    ((118, 87), (130, 63), (151, 36)),
    ((167, 11), (193, 33), (211, 59)),
    ((230, 86), (241, 121), (242, 152)),
    ((250, 197), (242, 235), (215, 258)),
    ((195, 275), (171, 270), (156, 252)),
    ((138, 277), (108, 296), (71, 294)),
    ((36, 295), (13, 273), (15, 240)),
    ((17, 201), (63, 142), (105, 113)),
    ((137, 92), (180, 91), (207, 108)),
    ((222, 117), (234, 134), (242, 152)),
    ((269, 177), (296, 206), (305, 233)),
    ((322, 278), (282, 305), (245, 297)),
    ((203, 292), (173, 265), (156, 252)),
    ((111, 280), (78, 248), (65, 209)),
    ((50, 171), (82, 138), START),
)


def sample_weave():
    points = [START]
    start = START
    for first, second, end in CURVES:
        for index in range(1, 25):
            t = index / 24
            s = 1 - t
            points.append(tuple(
                s**3 * a + 3 * s**2 * t * b + 3 * s * t**2 * c + t**3 * d
                for a, b, c, d in zip(start, first, second, end)
            ))
        start = end

    path = []
    distance = 0
    for (x, y), (next_x, next_y) in zip(points, points[1:]):
        dx, dy = next_x - x, next_y - y
        length = hypot(dx, dy)
        path.append((x, y, dx / length, dy / length, distance))
        distance += length
    return [(x, y, dx, dy, arc / distance) for x, y, dx, dy, arc in path]


def read_logo(palette):
    return subprocess.run([
        "ffmpeg", "-nostdin", "-v", "error", "-i", ASSETS / f"logo-{palette}.png",
        "-vf", f"scale={SIZE}:{SIZE}:flags=area", "-pix_fmt", "rgba",
        "-f", "rawvideo", "pipe:1",
    ], check=True, capture_output=True).stdout


def prepare(source):
    path = sample_weave()
    step = REFERENCE_SIZE / SIZE
    pixels = []
    for y in range(SIZE):
        for x in range(SIZE):
            # The untouched PNG supplies the outline and crossing edges.
            if source[4 * (y * SIZE + x) + 3] < 247:
                continue
            px, py = (x + 0.5) * step, (y + 0.5) * step
            cx, cy, tx, ty, arc = min(path, key=lambda p: (p[0] - px)**2 + (p[1] - py)**2)
            distance = hypot(cx - px, cy - py)
            if distance < 23:
                lateral = ((px - cx) * ty - (py - cy) * tx) / 23
                weight = 1 - (distance / 23)**2
                pixels.append((x, y, tx, ty, arc, lateral, weight))
    return pixels


def read_surface(source, x, y):
    x0, y0 = int(x // 1), int(y // 1)
    dx, dy = x - x0, y - y0
    totals = [0.0, 0.0, 0.0]
    weight = 0.0
    for col, row, factor in (
        (x0, y0, (1 - dx) * (1 - dy)), (x0 + 1, y0, dx * (1 - dy)),
        (x0, y0 + 1, (1 - dx) * dy), (x0 + 1, y0 + 1, dx * dy),
    ):
        if 0 <= col < SIZE and 0 <= row < SIZE:
            offset = 4 * (row * SIZE + col)
            alpha = source[offset + 3] / 255
            for channel in range(3):
                totals[channel] += source[offset + channel] * alpha * factor
            weight += alpha * factor
    if weight > 0.98:
        return tuple(total / weight for total in totals)
    return None


def render(source, pixels, phase):
    overlay = bytearray(SIZE * SIZE * 4)
    for x, y, tx, ty, arc, lateral, weight in pixels:
        angle = tau * (arc - phase)
        band = exp(2.8 * (cos(angle) - 1))
        fold = sin(2 * angle) * band
        delta = 4.8 * fold * weight
        surface = read_surface(source, x - tx * delta, y - ty * delta)
        if surface is None:
            continue
        # Move the original texture along the ribbon and shade the traveling fold.
        shade = 0.28 * cos(2 * angle + pi / 4) * band
        # A soft reflection rolls across the width of the traveling fold.
        reflection_center = 0.25 * sin(2 * angle)
        reflection_width = exp(-((lateral - reflection_center) / 0.42)**2)
        reflection_length = exp(6 * (cos(angle - 0.12) - 1))
        shade += 0.62 * reflection_length * reflection_width
        rgb = tuple(
            round(c + ((255 - c) if shade > 0 else c) * shade) for c in surface
        )
        opacity = round(245 * weight * band)
        index = 4 * (y * SIZE + x)
        overlay[index:index + 4] = bytes((*rgb, opacity))
    return overlay


def transparent_background(target):
    # Frame disposal clears to the animation background color.
    subprocess.run([
        "webpmux", "-set", "bgcolor", "0,0,0,0", target, "-o", target,
    ], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def build_readme_mark(palette, frames):
    # The README needs the base PNG and the moving overlay in a single image.
    target = ASSETS / f"ribbon-{palette}-mark.webp"
    scale = f"scale={README_SIZE}:{README_SIZE}:flags=lanczos"
    layers = (
        f"[0:v]{scale},format=rgba[logo];"
        f"[1:v]{scale},format=rgba[motion];"
        "[logo][motion]overlay=shortest=1:format=rgb,format=bgra"
    )
    subprocess.run([
        "ffmpeg", "-nostdin", "-v", "error", "-y",
        "-loop", "1", "-framerate", str(FPS), "-i", ASSETS / f"logo-{palette}.png",
        "-f", "rawvideo", "-pixel_format", "rgba", "-video_size", f"{SIZE}x{SIZE}",
        "-framerate", str(FPS), "-i", "pipe:0", "-filter_complex", layers,
        "-c:v", "libwebp_anim", "-quality", "76", "-compression_level", "5", "-loop", "0",
        target,
    ], input=frames, check=True)
    transparent_background(target)


def build():
    for palette in ("glacier", "graphite"):
        source = read_logo(palette)
        pixels = prepare(source)
        # Phase 1 repeats phase 0, so the encoder only gets frames from [0, 1).
        frames = b"".join(render(source, pixels, index / FRAMES) for index in range(FRAMES))
        target = ASSETS / f"ribbon-{palette}.webp"
        subprocess.run([
            "ffmpeg", "-nostdin", "-v", "error", "-y",
            "-f", "rawvideo", "-pixel_format", "rgba", "-video_size", f"{SIZE}x{SIZE}",
            "-framerate", str(FPS), "-i", "pipe:0", "-c:v", "libwebp_anim",
            "-quality", "82", "-compression_level", "5", "-loop", "0",
            target,
        ], input=frames, check=True)
        transparent_background(target)
        build_readme_mark(palette, frames)


if __name__ == "__main__":
    build()
