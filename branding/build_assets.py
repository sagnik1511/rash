"""Build the RASH banners and favicon from the two publishing logo PNGs."""

import base64
from pathlib import Path
import subprocess


ASSETS = Path(__file__).resolve().parents[1] / "docs" / "assets" / "brand"

PROJECT_NAME = "Robust Algebraic System for Hypercomputing"
DESCRIPTION = "High-performance C++ tensor and autograd library for scientific computing."

# Background start/end, title, subtitle, and mesh accent.
PALETTES = {
    ("glacier", "light"): ("#f6faff", "#dcecff", "#102347", "#365375", "#346cc1"),
    ("glacier", "dark"): ("#0c1425", "#132e51", "#f4f8ff", "#c5daef", "#72baf8"),
    ("graphite", "light"): ("#fafbfc", "#e4e8ee", "#17202c", "#3c4d61", "#657588"),
    ("graphite", "dark"): ("#11141b", "#232b37", "#f4f7fa", "#c9d3df", "#a9b6c7"),
}


def data_uri(name, size=None):
    path = ASSETS / f"logo-{name}.png"
    if size is None:
        image = path.read_bytes()
    else:
        command = [
            "ffmpeg", "-nostdin", "-v", "error", "-i", str(path),
            "-vf", f"scale={size}:{size}:flags=lanczos",
            "-frames:v", "1", "-c:v", "png", "-threads", "1", "-f", "image2pipe", "pipe:1",
        ]
        image = subprocess.run(command, check=True, capture_output=True).stdout
    return f"data:image/png;base64,{base64.b64encode(image).decode('ascii')}"


def banner(theme, mode, colors):
    start, end, title, subtitle, accent = colors
    return f"""<svg xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink"
     width="1120" height="280" viewBox="0 0 1120 280" role="img" aria-labelledby="title desc">
  <title id="title">RASH — {PROJECT_NAME}</title>
  <desc id="desc">{DESCRIPTION} {theme.title()} edition, {mode} background.</desc>
  <defs>
    <linearGradient id="surface" x1="0" y1="0" x2="1" y2="0.8">
      <stop stop-color="{start}"/>
      <stop offset="1" stop-color="{end}"/>
    </linearGradient>
    <radialGradient id="halo">
      <stop stop-color="{accent}" stop-opacity="0.19"/>
      <stop offset="1" stop-color="{accent}" stop-opacity="0"/>
    </radialGradient>
    <clipPath id="frame"><rect width="1120" height="280" rx="24"/></clipPath>
  </defs>
  <g clip-path="url(#frame)">
    <rect width="1120" height="280" fill="url(#surface)"/>
    <ellipse cx="896" cy="140" rx="215" ry="168" fill="url(#halo)"/>
    <g fill="none" stroke="{accent}" stroke-opacity="0.20" stroke-width="1.2">
      <path d="M733 244 895 22l162 222H733z"/>
      <path d="M789 224 895 79l106 145H789z" stroke-dasharray="4 6"/>
      <path d="M741 248h309M895 23v234" stroke-opacity="0.12"/>
    </g>
    <path d="M69 71h46" stroke="{accent}" stroke-width="4" stroke-linecap="round"/>
    <text x="65" y="151" fill="{title}" font-family="Inter, Helvetica, Arial, sans-serif"
          font-size="96" font-weight="800" letter-spacing="1">RASH</text>
    <text x="70" y="191" fill="{title}" font-family="Inter, Helvetica, Arial, sans-serif"
          font-size="28" font-weight="600">{PROJECT_NAME}</text>
    <text x="70" y="226" fill="{subtitle}" font-family="Inter, Helvetica, Arial, sans-serif"
          font-size="19">{DESCRIPTION}</text>
    <image x="782" y="29" width="226" height="226" xlink:href="{data_uri(theme)}"/>
  </g>
</svg>
"""


def favicon():
    return f"""<svg xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink"
     width="64" height="64" viewBox="0 0 64 64">
  <title>RASH</title>
  <image width="64" height="64" xlink:href="{data_uri('glacier', 48)}"/>
</svg>
"""


for (theme, mode), colors in PALETTES.items():
    (ASSETS / f"{theme}-{mode}.svg").write_text(banner(theme, mode, colors), encoding="utf-8")
(ASSETS / "favicon.svg").write_text(favicon(), encoding="utf-8")
