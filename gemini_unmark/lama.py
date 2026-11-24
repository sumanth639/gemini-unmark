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


def get_scaled_watermark_box(width: int, height: int) -> Tuple[int, int, int, int]:
    """Calculate corner watermark bounding box for any image resolution (16:9, 9:16, 1:1, 4:3, etc.)."""
    scale = max(0.4, min(width, height) / 768.0)
    bx0 = int(round(width - 138 * scale))
    by0 = int(round(height - 138 * scale))
    bx1 = int(round(width - 26 * scale))
    by1 = int(round(height - 24 * scale))
    return (max(0, bx0), max(0, by0), min(width, bx1), min(height, by1))


def create_precise_sparkle_mask(
    box: Tuple[int, int, int, int] = DEFAULT_BOX,
    grow: int = 3,
) -> Tuple[np.ndarray, Tuple[int, int, int, int]]:
    """Generate a precise concave star mask fitting the watermark box.

    If the box covers the full Gemini dual-star logo (width, height >= 50),
    both the primary star and the secondary star are precisely masked.
    Otherwise, a single precise 4-point star is masked.
    Returns (mask_crop, (x0, y0, x1, y1)).
    """
    x0, y0, x1, y1 = box
    w = max(16, x1 - x0)
    h = max(16, y1 - y0)

    # Precise 50x50 control points of the Gemini 4-point sparkle logo
    base_pts = [
        [25.0, 0.0],
        [28.0, 11.0],
        [36.0, 19.0],
        [50.0, 25.0],
        [36.0, 31.0],
        [28.0, 39.0],
        [25.0, 50.0],
        [22.0, 39.0],
        [14.0, 31.0],
        [0.0, 25.0],
        [14.0, 19.0],
        [22.0, 11.0],
    ]

    def make_star(sz_x: int, sz_y: int) -> np.ndarray:
        scale_x = sz_x / 50.0
        scale_y = sz_y / 50.0
        pts = np.array([[p[0] * scale_x, p[1] * scale_y] for p in base_pts], dtype=np.int32)
        star = np.zeros((sz_y, sz_x), dtype=np.uint8)
        cv2.fillPoly(star, [pts], 255)
        return star

    mask = np.zeros((h, w), dtype=np.uint8)

    if w >= 50 and h >= 50:
        # Dual-star Gemini sparkle: Primary (top-left) + Secondary (bottom-right)
        p_w = int(w * 0.58)
        p_h = int(h * 0.58)
        star1 = make_star(p_w, p_h)
        px0 = max(0, int(w * 0.04))
        py0 = max(0, int(h * 0.04))
        mask[py0 : py0 + p_h, px0 : px0 + p_w] = cv2.bitwise_or(
            mask[py0 : py0 + p_h, px0 : px0 + p_w], star1
        )

        s_w = int(w * 0.38)
        s_h = int(h * 0.38)
        star2 = make_star(s_w, s_h)
        sx0 = min(w - s_w, int(w * 0.58))
        sy0 = min(h - s_h, int(h * 0.58))
        mask[sy0 : sy0 + s_h, sx0 : sx0 + s_w] = cv2.bitwise_or(
            mask[sy0 : sy0 + s_h, sx0 : sx0 + s_w], star2
        )
    else:
        # Single star
        mask = make_star(w, h)

    if grow > 0:
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * grow + 1, 2 * grow + 1))
        mask = cv2.dilate(mask, k, iterations=1)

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
        full_mask = None
        cx, cy = w - 70, h - 70

        # 1. Automatic multi-scale watermark localization
        if auto_detect:
            det = self.detector.detect(img_bgr, grow=grow)
            if det.detected and det.stars:
                full_mask = np.zeros((h, w), dtype=np.uint8)
                for s in det.stars:
                    sz = int(s.size * 1.25) + 4
                    r = sz // 2
                    poly = render_star_polygon(sz)
                    sx0 = max(0, s.x - r)
                    sy0 = max(0, s.y - r)
                    sx1 = min(w, s.x - r + sz)
                    sy1 = min(h, s.y - r + sz)
                    pw = sx1 - sx0
                    ph = sy1 - sy0
                    if pw > 0 and ph > 0:
                        poly_resized = cv2.resize(poly, (pw, ph), interpolation=cv2.INTER_NEAREST)
                        full_mask[sy0:sy1, sx0:sx1] = cv2.bitwise_or(
                            full_mask[sy0:sy1, sx0:sx1], poly_resized
                        )

                k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
                full_mask = cv2.dilate(full_mask, k, iterations=1)

                cx = int(np.mean([s.x for s in det.stars]))
                cy = int(np.mean([s.y for s in det.stars]))
                box = (max(0, cx - 64), max(0, cy - 64), min(w, cx + 64), min(h, cy + 64))

        if full_mask is None:
            if box is None or box == DEFAULT_BOX:
                box = get_scaled_watermark_box(w, h)
            x0, y0, x1, y1 = box
            star_mask, _ = create_precise_sparkle_mask(box, grow=grow)
            full_mask = np.zeros((h, w), dtype=np.uint8)
            full_mask[y0 : y0 + star_mask.shape[0], x0 : x0 + star_mask.shape[1]] = star_mask
            cx = (x0 + x1) // 2
            cy = (y0 + y1) // 2

        x0, y0, x1, y1 = box or (cx - 50, cy - 50, cx + 50, cy + 50)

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
