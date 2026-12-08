"""Which image formats the app reads, and the one place their decoders load.

Pillow reads PNG, JPEG, WebP, BMP, GIF, AVIF, TIFF and JPEG 2000 itself.
JPEG XL comes from ``pillow-jxl-plugin``, which registers itself with Pillow
when imported. ``neme_anima/__init__.py`` imports this module, so any code in
the package that opens an image can read JPEG XL.
"""

from __future__ import annotations

import numpy as np
from PIL import Image

try:  # registers the .jxl opener with Pillow
    import pillow_jxl  # noqa: F401
    JXL_AVAILABLE = True
except ImportError:  # pragma: no cover - the plugin is a hard dependency
    JXL_AVAILABLE = False

# Formats read as manga pages, hand-added frames and refs.
READABLE_EXTENSIONS = frozenset({
    ".png", ".jpg", ".jpeg", ".webp", ".bmp", ".gif",
    ".avif", ".tif", ".tiff", ".jp2",
} | ({".jxl"} if JXL_AVAILABLE else set()))

# Formats every current browser shows in an <img>. Anything else readable is
# converted to PNG before the UI has to display it.
BROWSER_EXTENSIONS = frozenset({".png", ".jpg", ".jpeg", ".webp", ".bmp", ".gif", ".avif"})


def to_rgb(img: Image.Image) -> Image.Image:
    """Convert any decoded image to 8-bit RGB.

    16-bit and float images (``I;16``, ``I``, ``F``, which JPEG XL, TIFF and
    PNG can produce) are scaled to 0–255 first: Pillow's own ``convert``
    clips them, which turns a 16-bit page almost white.
    """
    if img.mode in ("I;16", "I;16B", "I;16L", "I", "F"):
        arr = np.asarray(img, dtype=np.float64)
        if img.mode.startswith("I;16"):
            arr = arr / 257.0
        elif img.mode == "I":
            arr = arr / 257.0 if arr.max(initial=0) > 255 else arr
        else:  # "F": libjxl gives 0..1, other writers 0..255
            arr = arr * 255.0 if arr.max(initial=0) <= 1.0 else arr
        img = Image.fromarray(np.clip(arr + 0.5, 0, 255).astype(np.uint8), mode="L")
    return img.convert("RGB")
