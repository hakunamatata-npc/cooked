"""Generate ui/icon.png and ui/icon.ico (multi-size) with Pillow - no binary assets in git."""
from __future__ import annotations

import os

from PIL import Image, ImageDraw

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), os.pardir))


def draw(size: int = 256) -> Image.Image:
    s = size / 256.0
    img = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    d.rounded_rectangle([8 * s, 8 * s, 248 * s, 248 * s], radius=52 * s, fill=(2, 132, 199, 255))
    d.rounded_rectangle([8 * s, 8 * s, 248 * s, 128 * s], radius=52 * s, fill=(14, 165, 233, 255))
    d.rectangle([8 * s, 90 * s, 248 * s, 128 * s], fill=(14, 165, 233, 255))
    # page
    d.polygon([(72 * s, 46 * s), (168 * s, 46 * s), (196 * s, 74 * s), (196 * s, 212 * s), (72 * s, 212 * s)],
              fill=(248, 250, 252, 255))
    d.polygon([(168 * s, 46 * s), (168 * s, 74 * s), (196 * s, 74 * s)], fill=(186, 230, 253, 255))
    for i, w in enumerate((96, 80, 104, 64)):
        y = (96 + i * 26) * s
        d.rounded_rectangle([90 * s, y, (90 + w) * s, y + 9 * s], radius=4 * s, fill=(30, 41, 59, 255))
    # scan line
    d.rounded_rectangle([52 * s, 150 * s, 216 * s, 160 * s], radius=5 * s, fill=(34, 197, 94, 255))
    return img


def main():
    out = os.path.join(ROOT, "ui")
    os.makedirs(out, exist_ok=True)
    big = draw(256)
    big.save(os.path.join(out, "icon.png"))
    big.save(os.path.join(out, "icon.ico"), sizes=[(16, 16), (24, 24), (32, 32), (48, 48), (64, 64), (128, 128), (256, 256)])
    print("icon written to", out)


if __name__ == "__main__":
    main()
