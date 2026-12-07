"""Build the transparent README ribbon animations from the original brand art."""

import math
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

import numpy as np

from build_ribbon import ASSETS, REFERENCE_SIZE, SIZE as OVERLAY_SIZE, sample_weave


SIZE = 512
FPS = 24
DURATION = 3
CONCEPTS = Path(__file__).resolve().parent / "concepts"


def prepare(source, size):
    """Return a renderer for the closed ribbon path at the requested resolution."""
    sample = np.asarray(sample_weave(), dtype=np.float32)
    raw = subprocess.check_output([
        'ffmpeg', '-nostdin', '-v', 'error', '-i', str(source),
        '-vf', f'scale={size}:{size}:flags=lanczos,format=rgba',
        '-frames:v', '1', '-f', 'rawvideo', '-',
    ])
    rgba = np.frombuffer(raw, dtype=np.uint8).reshape(size, size, 4)
    reference_scale = REFERENCE_SIZE / size

    y, x = np.nonzero(rgba[:, :, 3] >= 247)
    path_rows = np.empty((len(x), sample.shape[1]), dtype=np.float32)
    for start in range(0, len(x), 2048):
        end = min(start + 2048, len(x))
        dx = (x[start:end, None] + 0.5) * reference_scale - sample[None, :, 0]
        dy = (y[start:end, None] + 0.5) * reference_scale - sample[None, :, 1]
        nearest = np.argmin(dx * dx + dy * dy, axis=1)
        path_rows[start:end] = sample[nearest]

    cx, cy, tx, ty, arc = path_rows.T
    dx = (x + 0.5) * reference_scale - cx
    dy = (y + 0.5) * reference_scale - cy
    distance = np.hypot(dx, dy)
    mask = distance < 23
    x, y, tx, ty, arc = (item[mask] for item in (x, y, tx, ty, arc))
    weight = (1.0 - (distance[mask] / 23.0) ** 2).astype(np.float32)
    lateral = ((dx[mask] * ty - dy[mask] * tx) / 23.0).astype(np.float32)
    base_rgb = rgba[y, x, :3].astype(np.float32)
    source_alpha = rgba[:, :, 3].astype(np.float32) / 255.0
    source_color = rgba[:, :, :3].astype(np.float32) * source_alpha[:, :, None]

    def frame_at(phase):
        angle = math.tau * (arc - phase)
        band = np.exp(2.8 * (np.cos(angle) - 1.0))
        delta = (4.8 * size / OVERLAY_SIZE) * np.sin(2 * angle) * band * weight
        sx, sy = x - tx * delta, y - ty * delta
        x0, y0 = np.floor(sx).astype(int), np.floor(sy).astype(int)
        frac_x = (sx - x0).astype(np.float32)
        frac_y = (sy - y0).astype(np.float32)

        alpha = np.zeros(len(x), dtype=np.float32)
        color = np.zeros((len(x), 3), dtype=np.float32)
        for ox, oy, fraction in (
            (0, 0, (1 - frac_x) * (1 - frac_y)),
            (1, 0, frac_x * (1 - frac_y)),
            (0, 1, (1 - frac_x) * frac_y),
            (1, 1, frac_x * frac_y),
        ):
            u, v = x0 + ox, y0 + oy
            inside = (u >= 0) & (u < size) & (v >= 0) & (v < size)
            safe_u, safe_v = u[inside], v[inside]
            alpha[inside] += fraction[inside] * source_alpha[safe_v, safe_u]
            color[inside] += fraction[inside, None] * source_color[safe_v, safe_u]

        active = alpha > 0.98
        surface = color[active] / alpha[active, None]
        theta, coverage = angle[active], band[active]
        reflected_center = 0.25 * np.sin(2 * theta)
        reflected_width = np.exp(-((lateral[active] - reflected_center) / 0.42) ** 2)
        reflected_length = np.exp(6 * (np.cos(theta - 0.12) - 1))
        shade = 0.28 * np.cos(2 * theta + math.pi / 4) * coverage
        shade += 0.62 * reflected_length * reflected_width
        shade = shade[:, None]
        highlight = surface + np.where(shade > 0, 255 - surface, surface) * shade
        opacity = ((245 / 255) * weight[active] * coverage)[:, None]
        painted = np.rint(base_rgb[active] + opacity * (highlight - base_rgb[active]))
        frame = rgba.copy()
        frame[y[active], x[active], :3] = np.clip(painted, 0, 255).astype(np.uint8)
        return frame
    return frame_at


def build(palette):
    source = CONCEPTS / f"{palette}.png"
    if not source.exists():
        source = ASSETS / f"logo-{palette}.png"
    render = prepare(source, SIZE)
    frames = FPS * DURATION
    target = ASSETS / f"ribbon-{palette}-readme.webp"

    with TemporaryDirectory() as temporary:
        staged = Path(temporary) / "ribbon.webp"
        process = subprocess.Popen([
            "ffmpeg", "-nostdin", "-v", "error", "-y",
            "-f", "rawvideo", "-pixel_format", "rgba", "-video_size", f"{SIZE}x{SIZE}",
            "-framerate", str(FPS), "-i", "pipe:0",
            "-c:v", "libwebp_anim", "-quality", "80", "-compression_level", "5",
            "-loop", "0", staged,
        ], stdin=subprocess.PIPE)
        try:
            for index in range(frames):
                process.stdin.write(render(index / frames).tobytes())
        finally:
            process.stdin.close()
            status = process.wait()
        if status:
            raise RuntimeError("FFmpeg could not encode the ribbon")

        subprocess.run([
            "webpmux", "-set", "bgcolor", "0,0,0,0", staged, "-o", target,
        ], check=True)


if __name__ == "__main__":
    for palette in ("glacier", "graphite"):
        build(palette)
