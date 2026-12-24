"""Generate high-resolution macOS .icns and Windows .ico app icons for RestorePhoto Studio."""

from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
ASSETS_DIR = ROOT / "desktop-shell" / "icons"


def render_master_icon(size: int = 1024) -> Image.Image:
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
    nx = xx / size
    ny = yy / size

    # Rich dark sapphire-to-cyan studio gradient background inside macOS rounded squircle
    r = np.clip(18 + 26 * (1 - ny) + 20 * nx, 0, 255)
    g = np.clip(28 + 85 * (1 - ny) + 55 * nx, 0, 255)
    b = np.clip(58 + 165 * (1 - ny) + 30 * nx, 0, 255)
    bg = np.stack([r, g, b, np.full_like(r, 255)], axis=-1).astype(np.uint8)
    base = Image.fromarray(bg, mode="RGBA")

    # Apply smooth squircle alpha mask with padding
    mask = Image.new("L", (size, size), 0)
    mdraw = ImageDraw.Draw(mask)
    pad = int(size * 0.08)
    radius = int(size * 0.21)
    mdraw.rounded_rectangle([pad, pad, size - pad, size - pad], radius=radius, fill=255)
    base.putalpha(mask)

    # Draw Split-View Photo Frame emblem (left monochrome silver, right vibrant restored emerald/sky/gold)
    overlay = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)

    fx0, fy0, fx1, fy1 = int(size * 0.23), int(size * 0.25), int(size * 0.77), int(size * 0.75)
    mid_x = size // 2

    # Left half: classic monochrome silver print
    draw.rounded_rectangle([fx0, fy0, mid_x, fy1], radius=36, fill=(215, 222, 232, 240))
    # Right half: restored full-color warm gold & sky blue
    draw.rounded_rectangle([mid_x - 16, fy0, fx1, fy1], radius=36, fill=(56, 189, 248, 245))
    # Cover left overlap cleanly
    draw.rectangle([mid_x - 24, fy0, mid_x, fy1], fill=(215, 222, 232, 240))
    draw.rectangle([mid_x, fy0, mid_x + 24, fy1], fill=(56, 189, 248, 245))

    # Stylized mountain/horizon silhouette inside photo card
    poly_left = [(fx0 + 24, fy1 - 28), (fx0 + 130, fy0 + 210), (mid_x, fy0 + 275), (mid_x, fy1 - 28)]
    poly_right = [(mid_x, fy1 - 28), (mid_x, fy0 + 275), (fx1 - 125, fy0 + 185), (fx1 - 24, fy1 - 28)]
    draw.polygon(poly_left, fill=(72, 80, 94, 255))
    draw.polygon(poly_right, fill=(16, 155, 112, 255))

    # Sun / warm highlight on restored right side
    sr = int(size * 0.048)
    sx, sy = int(size * 0.65), int(size * 0.36)
    draw.ellipse([sx - sr, sy - sr, sx + sr, sy + sr], fill=(252, 211, 77, 255))

    # Crisp white photo border & center split-slider line + handle
    draw.rounded_rectangle([fx0, fy0, fx1, fy1], radius=36, outline=(255, 255, 255, 245), width=18)
    draw.line([(mid_x, fy0 - 26), (mid_x, fy1 + 26)], fill=(255, 255, 255, 255), width=16)
    kr = int(size * 0.055)
    cy = size // 2
    draw.ellipse([mid_x - kr, cy - kr, mid_x + kr, cy + kr], fill=(18, 22, 31, 255), outline=(255, 255, 255, 255), width=14)

    return Image.alpha_composite(base, overlay)


def main() -> None:
    ASSETS_DIR.mkdir(parents=True, exist_ok=True)
    master = render_master_icon(1024)
    png_path = ASSETS_DIR / "icon_1024.png"
    master.save(png_path, format="PNG")

    # Windows multi-resolution .ico
    ico_path = ASSETS_DIR / "RestorePhoto.ico"
    master.save(
        ico_path,
        format="ICO",
        sizes=[(16, 16), (32, 32), (48, 48), (64, 64), (128, 128), (256, 256)],
    )

    # macOS .icns via iconutil
    if sys.platform == "darwin" and shutil.which("iconutil"):
        iconset = ASSETS_DIR / "RestorePhoto.iconset"
        if iconset.exists():
            shutil.rmtree(iconset)
        iconset.mkdir(parents=True)
        specs = [
            (16, "icon_16x16.png"),
            (32, "icon_16x16@2x.png"),
            (32, "icon_32x32.png"),
            (64, "icon_32x32@2x.png"),
            (128, "icon_128x128.png"),
            (256, "icon_128x128@2x.png"),
            (256, "icon_256x256.png"),
            (512, "icon_256x256@2x.png"),
            (512, "icon_512x512.png"),
            (1024, "icon_512x512@2x.png"),
        ]
        for px, name in specs:
            resized = master.resize((px, px), Image.Resampling.LANCZOS)
            resized.save(iconset / name, format="PNG")
        icns_path = ASSETS_DIR / "RestorePhoto.icns"
        subprocess.run(["iconutil", "-c", "icns", str(iconset), "-o", str(icns_path)], check=True)
        shutil.rmtree(iconset)
        print("Generated:", icns_path, "and", ico_path)
    else:
        print("Generated:", png_path, "and", ico_path)


if __name__ == "__main__":
    main()
