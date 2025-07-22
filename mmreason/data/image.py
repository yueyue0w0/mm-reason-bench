"""Image preprocessing utilities.

Different VLMs have different image size constraints. We provide
sensible defaults; backend can override.
"""
from __future__ import annotations

from pathlib import Path
from typing import Sequence

from PIL import Image, ImageOps


def load_image(path: str | Path) -> Image.Image:
    img = Image.open(path)
    img = ImageOps.exif_transpose(img)  # honor EXIF orientation
    return img.convert("RGB")


def resize_long_side(img: Image.Image, max_side: int = 1024) -> Image.Image:
    w, h = img.size
    long = max(w, h)
    if long <= max_side:
        return img
    scale = max_side / long
    return img.resize((int(w * scale), int(h * scale)), Image.LANCZOS)


def make_grid(images: Sequence[Image.Image], cols: int = 2,
              pad: int = 4, bg=(255, 255, 255)) -> Image.Image:
    """Tile multi-image samples into a single image (some VLMs only take 1)."""
    if not images:
        raise ValueError("no images")
    # uniform cell size = max width/height
    cw = max(img.width for img in images) if images else 0
    ch = max(img.height for img in images) if images else 0
    rows = (len(images) + cols - 1) // cols
    W = cols * cw + (cols + 1) * pad
    H = rows * ch + (rows + 1) * pad
    canvas = Image.new("RGB", (W, H), bg)
    for i, img in enumerate(images):
        r, c = divmod(i, cols)
        x = pad + c * (cw + pad) + (cw - img.width) // 2
        y = pad + r * (ch + pad) + (ch - img.height) // 2
        canvas.paste(img, (x, y))
    return canvas



def pad_to_aspect(img: 'Image.Image', aspect: float = 1.0,
                  bg=(255, 255, 255)) -> 'Image.Image':
    """Letterbox to a target aspect ratio (W/H)."""
    w, h = img.size
    cur = w / max(h, 1)
    if abs(cur - aspect) < 1e-3:
        return img
    if cur > aspect:
        # too wide — pad height
        new_h = int(round(w / aspect))
        canvas = Image.new('RGB', (w, new_h), bg)
        canvas.paste(img, (0, (new_h - h) // 2))
    else:
        new_w = int(round(h * aspect))
        canvas = Image.new('RGB', (new_w, h), bg)
        canvas.paste(img, ((new_w - w) // 2, 0))
    return canvas
