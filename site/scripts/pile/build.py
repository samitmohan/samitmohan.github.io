"""Things photos -> the throwable pile: cut-out webps in public/things/pile and src/content/pile.json.

  swift scripts/pile/cut.swift public/things /tmp/pile-cut vinyl-2 ap-bhawan ps2 lamps uno vintage-items espresso-57 zippo-lighters
  uv run --no-project --python 3.12 --with pillow --with numpy --with scipy python scripts/pile/build.py /tmp/pile-cut

Each piece's outline is its convex hull (matter.js collides on it), as fractions of the image box.
"""
import json
import sys

import numpy as np
from PIL import Image
from scipy import ndimage
from scipy.spatial import ConvexHull

# (cut file, thing it shows, size: longest side in px at full column width).
# A cut file "name" is every instance Vision found; "name-i" is instance i alone.
PIECES = [
    ("vinyl-2", "vinyl records", 165),
    ("ap-bhawan", "ap bhavan ashoka road 110001", 165),
    ("ps2", "ps2 booting up and going past the loading screen on the first try", 150),
    ("lamps-1", "lamps", 140),
    ("uno-4", "winning at uno", 120),
    ("vintage-items", "vintage items", 112),
    ("espresso-57", "davidoff espresso 57 in the morning; yum", 105),
    ("uno-6", "winning at uno", 92),
    ("zippo-lighters", "zippo lighters", 70),
]
OUT = "public/things/pile"


def hull(alpha: np.ndarray, keep: int = 14) -> list[list[float]]:
    ys, xs = np.nonzero(alpha > 127)
    pts = np.c_[xs, ys].astype(float)
    h = pts[ConvexHull(pts).vertices]
    # Drop the vertex that adds the least area until `keep` remain; matter.js wants few, convex.
    while len(h) > keep:
        a, b, c = np.roll(h, 1, 0), h, np.roll(h, -1, 0)
        area = np.abs((b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (c[:, 0] - a[:, 0]) * (b[:, 1] - a[:, 1]))
        h = np.delete(h, area.argmin(), 0)
    H, W = alpha.shape
    return [[round(x / W, 3), round(y / H, 3)] for x, y in h]


def save(rgba: np.ndarray, name: str, thing: str, size: int) -> dict:
    a = rgba[..., 3]
    ys, xs = np.nonzero(a > 8)
    rgba = rgba[ys.min() : ys.max() + 1, xs.min() : xs.max() + 1].copy()
    # Soft edges still carry the old background; give them the nearest solid pixel's colour.
    _, (iy, ix) = ndimage.distance_transform_edt(rgba[..., 3] < 255, return_indices=True)
    rgba[..., :3] = rgba[iy, ix, :3]
    img = Image.fromarray(rgba)
    scale = 2 * size / max(img.size)  # 2x for retina at full size
    img = img.resize((round(img.width * scale), round(img.height * scale)), Image.LANCZOS)
    img.save(f"{OUT}/{name}.webp", quality=85, method=6)
    w, h = (round(v * size / max(img.size)) for v in img.size)
    return {"src": f"/things/pile/{name}.webp", "thing": thing, "w": w, "h": h, "hull": hull(np.array(img)[..., 3])}


cut = sys.argv[1]
pieces = [save(np.array(Image.open(f"{cut}/{f}.png").convert("RGBA")), f, thing, size) for f, thing, size in PIECES]
json.dump(pieces, open("src/content/pile.json", "w"), indent=1)
print(len(pieces), "pieces")
