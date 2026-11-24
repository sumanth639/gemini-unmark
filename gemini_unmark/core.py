"""Core image processing for gemini-unmark.

Gemini stamps a small semi-transparent white four-point sparkle near the
bottom-right corner of generated images. Two removal methods are provided:

* ``inpaint``  - mask the sparkle and fill it from surrounding pixels (OpenCV).
                 Needs no extra assets; best on smooth / low-detail corners.
* ``alpha``    - reverse the alpha blend using a calibrated alpha map.
                 Near-exact, but needs a map made with ``gemini-unmark calibrate``.

Only the *visible* mark is touched. Invisible watermarks (e.g. SynthID) are
embedded in the whole image and are not affected by this tool.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Tuple

import cv2
import numpy as np
from PIL import Image

SUPPORTED_EXTS = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff"}


@dataclass(frozen=True)
class Options:
    method: str = "lama"               # "lama" | "inpaint" | "alpha"
    size: Optional[int] = None         # sparkle box size in px (auto if None)
    margin: Optional[int] = None       # distance from right/bottom edge (auto if None)
    alpha_map: Optional[str] = None    # path to PNG made by `calibrate`
    radius: int = 3                    # inpaint radius
    grow: int = 4                      # extra px added around the sparkle mask
    jpeg_quality: int = 95


def default_geometry(width: int, height: int) -> Tuple[int, int]:
    """Heuristic (size, margin). Larger images get a larger mark.

    If your images differ, override with --size / --margin.
    """
    if width > 1024 or height > 1024:
        return 96, 56
    return 48, 32


def watermark_box(width: int, height: int, size: Optional[int] = None,
                  margin: Optional[int] = None) -> Tuple[int, int, int, int]:
    """Return (x0, y0, x1, y1) of the sparkle's bounding box."""
    d_size, d_margin = default_geometry(width, height)
    size = size or d_size
    margin = margin if margin is not None else d_margin
    x1, y1 = width - margin, height - margin
    return x1 - size, y1 - size, x1, y1


def star_mask(size: int, grow: int = 2) -> np.ndarray:
    """Procedural four-point star mask (uint8 0/255) filling a size x size box."""
    ys, xs = np.mgrid[0:size, 0:size].astype(np.float32)
    c = (size - 1) / 2.0
    u = np.abs(xs - c) / (size / 2.0)
    v = np.abs(ys - c) / (size / 2.0)
    m = ((u ** 0.7 + v ** 0.7) <= 1.0).astype(np.uint8) * 255
    if grow > 0:
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * grow + 1, 2 * grow + 1))
        m = cv2.dilate(m, k)
    return m


def load_alpha_map(path: str, size: int) -> np.ndarray:
    a = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    if a is None:
        raise FileNotFoundError(f"Cannot read alpha map: {path}")
    if a.shape != (size, size):
        a = cv2.resize(a, (size, size), interpolation=cv2.INTER_LINEAR)
    a = a.astype(np.float32) / 255.0
    a[a < 0.01] = 0.0          # drop sensor/compression noise
    return np.clip(a, 0.0, 0.97)  # avoid division blow-up


def remove_inpaint(rgb: np.ndarray, box: Tuple[int, int, int, int],
                   radius: int, grow: int) -> np.ndarray:
    x0, y0, x1, y1 = box
    h, w = rgb.shape[:2]
    pad = 16
    cx0, cy0 = max(0, x0 - pad), max(0, y0 - pad)
    cx1, cy1 = min(w, x1 + pad), min(h, y1 + pad)
    crop = np.ascontiguousarray(rgb[cy0:cy1, cx0:cx1])
    mask = np.zeros(crop.shape[:2], np.uint8)
    star = star_mask(x1 - x0, grow)
    mask[y0 - cy0:y1 - cy0, x0 - cx0:x1 - cx0] = star
    filled = cv2.inpaint(crop, mask, radius, cv2.INPAINT_TELEA)
    out = rgb.copy()
    out[cy0:cy1, cx0:cx1] = filled
    return out


def remove_alpha(rgb: np.ndarray, box: Tuple[int, int, int, int],
                 alpha: np.ndarray) -> np.ndarray:
    """Invert  watermarked = a*255 + (1-a)*original  (white logo)."""
    x0, y0, x1, y1 = box
    region = rgb[y0:y1, x0:x1].astype(np.float32)
    a = alpha[..., None]
    restored = (region - a * 255.0) / (1.0 - a)
    out = rgb.copy()
    out[y0:y1, x0:x1] = np.clip(restored + 0.5, 0, 255).astype(np.uint8)
    return out


def clean_array(rgb: np.ndarray, opts: Options) -> np.ndarray:
    h, w = rgb.shape[:2]
    box = watermark_box(w, h, opts.size, opts.margin)
    x0, y0, x1, y1 = box
    if x0 < 0 or y0 < 0 or x1 > w or y1 > h:
        raise ValueError(f"image {w}x{h} is too small for the watermark box {box}")
    if opts.method == "lama":
        from .lama import LamaInpainter
        inpainter = LamaInpainter()
        bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        cleaned_bgr = inpainter.inpaint(bgr, box=box, grow=opts.grow)
        return cv2.cvtColor(cleaned_bgr, cv2.COLOR_BGR2RGB)
    if opts.method == "alpha":
        if not opts.alpha_map:
            raise ValueError("--alpha-map is required for method 'alpha'")
        return remove_alpha(rgb, box, load_alpha_map(opts.alpha_map, x1 - x0))
    return remove_inpaint(rgb, box, opts.radius, opts.grow)


def process_file(src: Path, dst: Path, opts: Options) -> None:
    """Clean one image file, keeping format, EXIF and ICC profile where possible."""
    src, dst = Path(src), Path(dst)
    with Image.open(src) as im:
        fmt = im.format
        exif = im.info.get("exif")
        icc = im.info.get("icc_profile")
        has_alpha = im.mode in ("RGBA", "LA") or "transparency" in im.info
        rgba = im.convert("RGBA")
    arr = np.array(rgba)
    rgb, a = arr[..., :3], arr[..., 3]
    cleaned = clean_array(rgb, opts)
    if has_alpha:
        out = Image.fromarray(np.dstack([cleaned, a]), "RGBA")
    else:
        out = Image.fromarray(cleaned, "RGB")

    kw = {}
    if icc:
        kw["icc_profile"] = icc
    if fmt == "JPEG":
        kw.update(quality=opts.jpeg_quality, subsampling=0)
        if exif:
            kw["exif"] = exif
    elif fmt == "WEBP":
        kw.update(quality=opts.jpeg_quality, method=6)
        if exif:
            kw["exif"] = exif
    elif fmt == "PNG":
        kw["optimize"] = True
    dst.parent.mkdir(parents=True, exist_ok=True)
    out.save(dst, format=fmt, **kw)


def calibrate(src: Path, dst: Path, size: Optional[int], margin: Optional[int]) -> Tuple[int, int, int, int]:
    """Build an alpha map from a Gemini image whose background is flat BLACK.

    For a white logo over black:  pixel = alpha * 255,  so alpha = pixel / 255.
    """
    arr = np.array(Image.open(src).convert("RGB"))
    h, w = arr.shape[:2]
    box = watermark_box(w, h, size, margin)
    x0, y0, x1, y1 = box
    region = arr[y0:y1, x0:x1].astype(np.float32)
    alpha = region.mean(axis=2)
    cv2.imwrite(str(dst), np.clip(alpha, 0, 255).astype(np.uint8))
    return box
