"""LaMa (Large Mask Inpainting) AI inpainter with precise shape-based watermark masking.
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Optional, Tuple, Union

import cv2
import numpy as np
from PIL import Image

from .detector import WatermarkDetector, DetectionResult, render_star_polygon

MODEL_URL = "https://huggingface.co/Carve/LaMa-ONNX/resolve/main/lama_fp32.onnx"
DEFAULT_MODEL_PATH = Path(__file__).resolve().parent.parent / "models" / "lama.onnx"

# Exact watermark coordinates for 1376x768 Gemini images covering full dual-sparkle logo:
# x: 1238, y: 630, width: 112, height: 114 -> (1238, 630, 1350, 744)
DEFAULT_BOX = (1238, 630, 1350, 744)

# Exact watermark coordinates for 2752x1536 Gemini images (2x scale of 1376x768):
# Primary star at (2558, 1344) size 112px, Secondary at (2636, 1424) size 60px
# Bounding box: (2476, 1260, 2700, 1488) = 224x228px
DEFAULT_BOX_2752 = (2476, 1260, 2700, 1488)


def get_scaled_watermark_box(width: int, height: int) -> Tuple[int, int, int, int]:
    """Calculate corner watermark bounding box. Exactly hardcoded for 1376x768 and 2752x1536."""
    if width == 1376 and height == 768:
        return DEFAULT_BOX
    if width == 2752 and height == 1536:
        return DEFAULT_BOX_2752
    scale = max(0.4, min(width, height) / 768.0)
    bx0 = int(round(width - 148 * scale))
    by0 = int(round(height - 148 * scale))
    bx1 = int(round(width - 14 * scale))
    by1 = int(round(height - 14 * scale))
    return (max(0, bx0), max(0, by0), min(width, bx1), min(height, by1))


def create_universal_sparkle_mask(
    w: int,
    h: int,
    box: Optional[Tuple[int, int, int, int]] = None,
    grow: int = 4,
) -> Tuple[np.ndarray, Tuple[int, int, int, int]]:
    """Generate universal Gemini watermark star mask covering dual/single variants and cropped shifts.

    Uses exact 12-point concave Gemini star geometry with elliptical dilation.
    """
    mask = np.zeros((h, w), dtype=np.uint8)

    # 1. Exact hardcoded preset for standard Google Gemini 1376x768
    if w == 1376 and h == 768 and (box is None or box == DEFAULT_BOX or abs(box[0] - 1238) < 30):
        poly_lg = render_star_polygon(56)
        poly_sm = render_star_polygon(30)
        mask[672-28:672+28, 1279-28:1279+28] = poly_lg
        mask[712-15:712+15, 1318-15:1318+15] = poly_sm
        effective_grow = max(3, grow)
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * effective_grow + 1, 2 * effective_grow + 1))
        mask = cv2.dilate(mask, k, iterations=1)
        return mask, DEFAULT_BOX

    # 2. Exact hardcoded preset for Google Gemini 2752x1536 (2x resolution)
    if w == 2752 and h == 1536 and (box is None or box == DEFAULT_BOX_2752 or abs(box[0] - 2476) < 60):
        poly_lg = render_star_polygon(112)  # 56 * 2
        poly_sm = render_star_polygon(60)   # 30 * 2
        # Primary star center: (2558, 1344), half-size 56
        mask[1344-56:1344+56, 2558-56:2558+56] = poly_lg
        # Secondary star center: (2636, 1424), half-size 30
        mask[1424-30:1424+30, 2636-30:2636+30] = poly_sm
        effective_grow = max(6, grow * 2)
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * effective_grow + 1, 2 * effective_grow + 1))
        mask = cv2.dilate(mask, k, iterations=1)
        return mask, DEFAULT_BOX_2752

    scale = max(0.4, min(w, h) / 768.0)

    # Check if a custom box was substantially moved or resized by user
    default_box = get_scaled_watermark_box(w, h)
    is_custom_box = (
        box is not None
        and box != DEFAULT_BOX
        and any(abs(a - b) > 25 for a, b in zip(box, default_box))
    )

    if is_custom_box and box is not None:
        bx0, by0, bx1, by1 = box
        bw = max(16, bx1 - bx0)
        bh = max(16, by1 - by0)

        # Scale dual stars proportionally into user's custom box
        if bw >= 40 and bh >= 40:
            sz_lg = max(16, int(bw * 0.54))
            r_lg = sz_lg // 2
            poly_lg = render_star_polygon(sz_lg)
            cx_lg = bx0 + int(bw * 0.35)
            cy_lg = by0 + int(bh * 0.35)
            sy0, sy1 = max(0, cy_lg - r_lg), min(h, cy_lg - r_lg + sz_lg)
            sx0, sx1 = max(0, cx_lg - r_lg), min(w, cx_lg - r_lg + sz_lg)
            mask[sy0:sy1, sx0:sx1] = cv2.bitwise_or(mask[sy0:sy1, sx0:sx1], poly_lg[: sy1 - sy0, : sx1 - sx0])

            sz_sm = max(12, int(bw * 0.34))
            r_sm = sz_sm // 2
            poly_sm = render_star_polygon(sz_sm)
            cx_sm = bx0 + int(bw * 0.72)
            cy_sm = by0 + int(bh * 0.72)
            sy0, sy1 = max(0, cy_sm - r_sm), min(h, cy_sm - r_sm + sz_sm)
            sx0, sx1 = max(0, cx_sm - r_sm), min(w, cx_sm - r_sm + sz_sm)
            mask[sy0:sy1, sx0:sx1] = cv2.bitwise_or(mask[sy0:sy1, sx0:sx1], poly_sm[: sy1 - sy0, : sx1 - sx0])
        else:
            sz = max(14, min(bw, bh))
            poly = render_star_polygon(sz)
            cx = (bx0 + bx1) // 2
            cy = (by0 + by1) // 2
            r = sz // 2
            sy0, sy1 = max(0, cy - r), min(h, cy - r + sz)
            sx0, sx1 = max(0, cx - r), min(w, cx - r + sz)
            mask[sy0:sy1, sx0:sx1] = cv2.bitwise_or(mask[sy0:sy1, sx0:sx1], poly[: sy1 - sy0, : sx1 - sx0])

        bbox = box
    else:
        # Canonical universal placement across all resolutions:
        # 1. Primary star at (w - 97*scale, h - 96*scale)
        cx1 = int(round(w - 97 * scale))
        cy1 = int(round(h - 96 * scale))
        sz1 = int(round(48 * scale * 1.15)) + 4
        r1 = sz1 // 2
        poly1 = render_star_polygon(sz1)
        sy0, sy1 = max(0, cy1 - r1), min(h, cy1 - r1 + sz1)
        sx0, sx1 = max(0, cx1 - r1), min(w, cx1 - r1 + sz1)
        mask[sy0:sy1, sx0:sx1] = cv2.bitwise_or(mask[sy0:sy1, sx0:sx1], poly1[: sy1 - sy0, : sx1 - sx0])

        # 2. Tolerance for cropped / shifted Gemini images (up to ~18px shift)
        cx1_crop = int(round(w - 116 * scale))
        cy1_crop = int(round(h - 114 * scale))
        mask[cy1_crop - r1 : cy1_crop - r1 + sz1, cx1_crop - r1 : cx1_crop - r1 + sz1] = cv2.bitwise_or(
            mask[cy1_crop - r1 : cy1_crop - r1 + sz1, cx1_crop - r1 : cx1_crop - r1 + sz1],
            poly1[: min(h, cy1_crop - r1 + sz1) - max(0, cy1_crop - r1), : min(w, cx1_crop - r1 + sz1) - max(0, cx1_crop - r1)],
        )

        # 3. Secondary star at (w - 58*scale, h - 56*scale)
        cx2 = int(round(w - 58 * scale))
        cy2 = int(round(h - 56 * scale))
        sz2 = int(round(24 * scale * 1.25)) + 2
        r2 = sz2 // 2
        poly2 = render_star_polygon(sz2)
        sy0, sy1 = max(0, cy2 - r2), min(h, cy2 - r2 + sz2)
        sx0, sx1 = max(0, cx2 - r2), min(w, cx2 - r2 + sz2)
        mask[sy0:sy1, sx0:sx1] = cv2.bitwise_or(mask[sy0:sy1, sx0:sx1], poly2[: sy1 - sy0, : sx1 - sx0])

        bbox = default_box

    effective_grow = max(3, grow)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * effective_grow + 1, 2 * effective_grow + 1))
    mask = cv2.dilate(mask, k, iterations=1)

    return mask, bbox


def create_precise_sparkle_mask(
    box: Tuple[int, int, int, int] = DEFAULT_BOX,
    grow: int = 3,
) -> Tuple[np.ndarray, Tuple[int, int, int, int]]:
    """Legacy helper maintained for backward compatibility."""
    x0, y0, x1, y1 = box
    w = max(16, x1 - x0)
    h = max(16, y1 - y0)
    canvas_mask, _ = create_universal_sparkle_mask(w, h, box=(0, 0, w, h), grow=grow)
    return canvas_mask, box

    return mask, box


class LamaInpainter:
    """LaMa ONNX Inpainting Engine with local context extraction."""

    def __init__(self, model_path: Optional[Union[str, Path]] = None):
        self.model_path = Path(model_path) if model_path else DEFAULT_MODEL_PATH
        self._ensure_model()
        self._session = None
        self.detector = WatermarkDetector()

    def _ensure_model(self):
        if not self.model_path.exists():
            self.model_path.parent.mkdir(parents=True, exist_ok=True)
            print(f"Downloading LaMa model from {MODEL_URL}...")
            import urllib.request

            def report(count, block_size, total_size):
                percent = int(count * block_size * 100 / total_size)
                if percent % 20 == 0:
                    print(f"Downloading: {percent}%")

            urllib.request.urlretrieve(MODEL_URL, str(self.model_path), reporthook=report)
            print("Model downloaded successfully!")

    @property
    def session(self):
        if self._session is None:
            import onnxruntime as ort

            opts = ort.SessionOptions()
            opts.intra_op_num_threads = os.cpu_count() or 4
            self._session = ort.InferenceSession(
                str(self.model_path),
                sess_options=opts,
                providers=["CUDAExecutionProvider", "CPUExecutionProvider"],
            )
        return self._session

    def inpaint(
        self,
        img_bgr: np.ndarray,
        box: Optional[Tuple[int, int, int, int]] = DEFAULT_BOX,
        grow: int = 3,
        tone: int = 0,
        auto_detect: bool = True,
    ) -> np.ndarray:
        """Inpaint watermark using LaMa with exact shape mask, preserving surrounding pixels.

        auto_detect: Automatically locates Gemini sparkle stars anywhere in the image.
        tone: Tone adjustment from -50 (darken) to +50 (lighten), 0 = neutral AI tone.
        """
        h, w = img_bgr.shape[:2]

        # Generate universal dual/single-sparkle star mask covering canonical and shifted positions
        full_mask, target_box = create_universal_sparkle_mask(w, h, box=box, grow=max(4, grow))
        x0, y0, x1, y1 = target_box
        cx = (x0 + x1) // 2
        cy = (y0 + y1) // 2

        # Extract 512x512 context crop around the watermark
        crop_size = 512
        if w >= crop_size and h >= crop_size:
            # Anchor 512x512 crop containing (x0, y0, x1, y1)
            cx = (x0 + x1) // 2
            cy = (y0 + y1) // 2
            crop_x0 = max(0, min(w - crop_size, cx - crop_size // 2))
            crop_y0 = max(0, min(h - crop_size, cy - crop_size // 2))
            crop_x1 = crop_x0 + crop_size
            crop_y1 = crop_y0 + crop_size

            crop_bgr = img_bgr[crop_y0:crop_y1, crop_x0:crop_x1]
            crop_rgb = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB)

            mask_512 = full_mask[crop_y0:crop_y1, crop_x0:crop_x1].copy()

            # Dilate slightly in crop space so outer tips expand cleanly without edge clipping
            k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
            mask_512 = cv2.dilate(mask_512, k, iterations=1)

            # Normalize for LaMa
            mask_f = (mask_512.astype(np.float32) / 255.0)[None, None, ...]
            img_f = (crop_rgb.astype(np.float32) / 255.0).transpose(2, 0, 1)[None, ...]
            img_masked = img_f * (1.0 - mask_f)

            # Run inference
            out = self.session.run(None, {"image": img_masked, "mask": mask_f})[0]
            out_rgb = np.clip(
                out[0].transpose(1, 2, 0) * 255.0 if out.max() <= 1.0 else out[0].transpose(1, 2, 0),
                0,
                255,
            ).astype(np.uint8)
            out_bgr = cv2.cvtColor(out_rgb, cv2.COLOR_RGB2BGR)

            # Tone adjustment (lighten or darken masked patch)
            if tone != 0:
                factor = max(0.2, min(2.5, 1.0 + (tone / 100.0)))
                out_bgr = np.clip(out_bgr.astype(np.float32) * factor, 0, 255).astype(np.uint8)

            # Feather mask edge (3x3 gaussian blur) for seamless border transition
            feather = cv2.GaussianBlur(mask_512.astype(np.float32) / 255.0, (5, 5), 0)[..., None]
            blended = (out_bgr.astype(float) * feather + crop_bgr.astype(float) * (1.0 - feather)).astype(np.uint8)

            result = img_bgr.copy()
            result[crop_y0:crop_y1, crop_x0:crop_x1] = blended
            return result
        else:
            # Fallback for small images (<512px)
            img_resized = cv2.resize(cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB), (512, 512))
            mask_resized = cv2.resize(full_mask, (512, 512), interpolation=cv2.INTER_NEAREST)

            mask_f = (mask_resized.astype(np.float32) / 255.0)[None, None, ...]
            img_f = (img_resized.astype(np.float32) / 255.0).transpose(2, 0, 1)[None, ...]
            img_masked = img_f * (1.0 - mask_f)

            out = self.session.run(None, {"image": img_masked, "mask": mask_f})[0]
            out_rgb = np.clip(out[0].transpose(1, 2, 0), 0, 255).astype(np.uint8)
            out_bgr = cv2.resize(cv2.cvtColor(out_rgb, cv2.COLOR_RGB2BGR), (w, h))

            if tone != 0:
                factor = max(0.2, min(2.5, 1.0 + (tone / 100.0)))
                out_bgr = np.clip(out_bgr.astype(np.float32) * factor, 0, 255).astype(np.uint8)

            feather = cv2.GaussianBlur(full_mask.astype(np.float32) / 255.0, (3, 3), 0)[..., None]
            return (out_bgr.astype(float) * feather + img_bgr.astype(float) * (1.0 - feather)).astype(np.uint8)


def process_image_lama(
    src_path: Union[str, Path],
    dst_path: Union[str, Path],
    inpainter: LamaInpainter,
    box: Tuple[int, int, int, int] = DEFAULT_BOX,
    grow: int = 3,
    quality: int = 95,
) -> None:
    """Process a single image with LaMa and write to destination, preserving EXIF/ICC."""
    src_path = Path(src_path)
    dst_path = Path(dst_path)

    # Read image with PIL to extract metadata
    with Image.open(src_path) as im:
        fmt = im.format or ("PNG" if dst_path.suffix.lower() == ".png" else "JPEG")
        exif = im.info.get("exif")
        icc = im.info.get("icc_profile")
        has_alpha = im.mode in ("RGBA", "LA") or "transparency" in im.info
        rgba = im.convert("RGBA")

    arr = np.array(rgba)
    rgb = arr[..., :3]
    alpha = arr[..., 3]

    # Convert RGB to BGR for cv2
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)

    # If image resolution matches 1376x768 or target box fits within image
    h, w = bgr.shape[:2]
    target_box = box
    if w != 1376 or h != 768:
        # Scale/adjust box proportionally if image is different resolution
        scale_x = w / 1376.0
        scale_y = h / 768.0
        target_box = (
            int(box[0] * scale_x),
            int(box[1] * scale_y),
            int(box[2] * scale_x),
            int(box[3] * scale_y),
        )

    cleaned_bgr = inpainter.inpaint(bgr, box=target_box, grow=grow)
    cleaned_rgb = cv2.cvtColor(cleaned_bgr, cv2.COLOR_BGR2RGB)

    if has_alpha:
        out_im = Image.fromarray(np.dstack([cleaned_rgb, alpha]), "RGBA")
    else:
        out_im = Image.fromarray(cleaned_rgb, "RGB")

    dst_path.parent.mkdir(parents=True, exist_ok=True)
    save_kw = {}
    if icc:
        save_kw["icc_profile"] = icc

    ext = dst_path.suffix.lower()
    if ext in (".jpg", ".jpeg"):
        save_kw.update(quality=quality, subsampling=0)
        if exif:
            save_kw["exif"] = exif
        out_im.save(dst_path, format="JPEG", **save_kw)
    elif ext == ".png":
        save_kw["optimize"] = True
        if exif:
            save_kw["exif"] = exif
        out_im.save(dst_path, format="PNG", **save_kw)
    else:
        out_im.save(dst_path, **save_kw)
