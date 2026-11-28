"""LaMa (Large Mask Inpainting) ONNX engine — pure neural synthesis fallback.

Responsibilities:
  - Accept an explicit binary mask (from WatermarkDetector) and inpaint only
    the masked pixels using LaMa ONNX.
  - No independent watermark detection.
  - No hardcoded resolution branches.
  - No DEFAULT_BOX constants driving placement logic.
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Optional, Tuple, Union

import cv2
import numpy as np
from PIL import Image

MODEL_URL          = "https://huggingface.co/Carve/LaMa-ONNX/resolve/main/lama_fp32.onnx"
DEFAULT_MODEL_PATH = Path(__file__).resolve().parent.parent / "models" / "lama.onnx"


class LamaInpainter:
    """LaMa ONNX Inpainting Engine — accepts an explicit mask, never self-detects."""

    def __init__(self, model_path: Optional[Union[str, Path]] = None):
        self.model_path = Path(model_path) if model_path else DEFAULT_MODEL_PATH
        self._ensure_model()
        self._session = None

    def _ensure_model(self):
        if not self.model_path.exists():
            self.model_path.parent.mkdir(parents=True, exist_ok=True)
            print(f"Downloading LaMa model from {MODEL_URL}...")
            import urllib.request

            req = urllib.request.Request(MODEL_URL, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req) as resp, open(self.model_path, "wb") as out_file:
                chunk_size = 1024 * 1024
                while True:
                    chunk = resp.read(chunk_size)
                    if not chunk:
                        break
                    out_file.write(chunk)
            print("Model downloaded.")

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

    # ------------------------------------------------------------------
    def inpaint_with_mask(
        self,
        img_bgr: np.ndarray,
        mask: Optional[np.ndarray],
        bounding_box: Tuple[int, int, int, int],
        grow: int = 3,
        tone: int = 0,
    ) -> np.ndarray:
        """
        Inpaint `img_bgr` using `mask` (uint8, 0/255).

        Only the region defined by `bounding_box` is submitted to LaMa inside a
        512×512 context crop; all other pixels in the original image are
        untouched.

        Parameters
        ----------
        mask         uint8 binary mask at full image resolution (255 = inpaint).
                     If None a small grow of `bounding_box` is used as a fallback.
        bounding_box (x0, y0, x1, y1) in full image coordinates.
        grow         Additional dilation to apply to the mask (pixels).
        tone         Integer tone shift [-50, +50] applied only inside the mask.
        """
        h, w = img_bgr.shape[:2]

        # ── Prepare mask ──────────────────────────────────────────────────────
        if mask is None:
            x0, y0, x1, y1 = bounding_box
            mask = np.zeros((h, w), dtype=np.uint8)
            mask[max(0, y0):min(h, y1), max(0, x0):min(w, x1)] = 255

        full_mask = mask.copy()
        if grow > 0:
            k = cv2.getStructuringElement(
                cv2.MORPH_ELLIPSE, (2 * grow + 1, 2 * grow + 1)
            )
            full_mask = cv2.dilate(full_mask, k, iterations=1)

        # ── Context crop (512×512) centred on bounding box ───────────────────
        x0, y0, x1, y1 = bounding_box
        cx = (x0 + x1) // 2
        cy = (y0 + y1) // 2
        crop_size = 512

        if w >= crop_size and h >= crop_size:
            cr_x0 = max(0, min(w - crop_size, cx - crop_size // 2))
            cr_y0 = max(0, min(h - crop_size, cy - crop_size // 2))
            cr_x1 = cr_x0 + crop_size
            cr_y1 = cr_y0 + crop_size

            crop_bgr  = img_bgr[cr_y0:cr_y1, cr_x0:cr_x1]
            crop_rgb  = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB)
            mask_crop = full_mask[cr_y0:cr_y1, cr_x0:cr_x1].copy()

            # Slight extra dilation within crop for clean tip coverage
            kk = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
            mask_crop = cv2.dilate(mask_crop, kk, iterations=1)

            mask_f = (mask_crop.astype(np.float32) / 255.0)[None, None]
            img_f  = (crop_rgb.astype(np.float32)  / 255.0).transpose(2, 0, 1)[None]
            img_in = img_f * (1.0 - mask_f)

            out    = self.session.run(None, {"image": img_in, "mask": mask_f})[0]
            out_np = out[0].transpose(1, 2, 0)
            if out_np.max() <= 1.0:
                out_np = out_np * 255.0
            out_rgb = np.clip(out_np, 0, 255).astype(np.uint8)
            out_bgr = cv2.cvtColor(out_rgb, cv2.COLOR_RGB2BGR)

            # Feathered composite (only on masked pixels)
            feather  = cv2.GaussianBlur(mask_crop.astype(np.float32) / 255.0, (5, 5), 0)[..., None]
            blended  = (out_bgr.astype(float) * feather
                        + crop_bgr.astype(float) * (1.0 - feather))

            result               = img_bgr.copy()
            result[cr_y0:cr_y1, cr_x0:cr_x1] = np.clip(blended, 0, 255).astype(np.uint8)
        else:
            # Small-image fallback: resize up, inpaint, resize back
            img_up  = cv2.resize(cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB),
                                 (crop_size, crop_size))
            mask_up = cv2.resize(full_mask, (crop_size, crop_size),
                                 interpolation=cv2.INTER_NEAREST)

            mask_f = (mask_up.astype(np.float32) / 255.0)[None, None]
            img_f  = (img_up.astype(np.float32) / 255.0).transpose(2, 0, 1)[None]
            out    = self.session.run(None, {"image": img_f * (1.0 - mask_f), "mask": mask_f})[0]
            out_np = np.clip(out[0].transpose(1, 2, 0) * 255.0
                             if out[0].max() <= 1.0
                             else out[0].transpose(1, 2, 0), 0, 255).astype(np.uint8)
            out_bgr = cv2.resize(cv2.cvtColor(out_np, cv2.COLOR_RGB2BGR), (w, h))

            feather = cv2.GaussianBlur(full_mask.astype(np.float32) / 255.0, (3, 3), 0)[..., None]
            result  = np.clip(
                out_bgr.astype(float) * feather + img_bgr.astype(float) * (1.0 - feather),
                0, 255,
            ).astype(np.uint8)

        # Tone shift (applied only inside the mask region)
        if tone != 0:
            factor = max(0.2, min(2.5, 1.0 + tone / 100.0))
            region = full_mask > 0
            region3 = region[..., None]
            result = np.where(
                region3,
                np.clip(result.astype(np.float32) * factor, 0, 255).astype(np.uint8),
                result,
            )

        return result

    # Convenience wrapper kept for backward compatibility
    def inpaint(
        self,
        img_bgr: np.ndarray,
        mask: Optional[np.ndarray] = None,
        bounding_box: Optional[Tuple[int, int, int, int]] = None,
        grow: int = 3,
        tone: int = 0,
        # Legacy kwargs accepted but ignored
        box=None,
        auto_detect=None,
    ) -> np.ndarray:
        if bounding_box is None and box is not None:
            bounding_box = box
        h, w = img_bgr.shape[:2]
        if bounding_box is None:
            bounding_box = (0, 0, w, h)
        return self.inpaint_with_mask(img_bgr, mask=mask, bounding_box=bounding_box,
                                      grow=grow, tone=tone)


def process_image_lama(
    src_path: Union[str, Path],
    dst_path: Union[str, Path],
    inpainter: LamaInpainter,
    mask: Optional[np.ndarray] = None,
    bounding_box: Optional[Tuple[int, int, int, int]] = None,
    grow: int = 3,
    quality: int = 95,
) -> None:
    """Process a single image with LaMa, preserving EXIF/ICC metadata."""
    src_path = Path(src_path)
    dst_path = Path(dst_path)

    with Image.open(src_path) as im:
        exif      = im.info.get("exif")
        icc       = im.info.get("icc_profile")
        has_alpha = im.mode in ("RGBA", "LA") or "transparency" in im.info
        rgba      = im.convert("RGBA")

    arr   = np.array(rgba)
    bgr   = cv2.cvtColor(arr[..., :3], cv2.COLOR_RGB2BGR)
    alpha = arr[..., 3]

    h, w = bgr.shape[:2]
    bb   = bounding_box or (0, 0, w, h)

    cleaned_bgr = inpainter.inpaint_with_mask(bgr, mask=mask, bounding_box=bb, grow=grow)
    cleaned_rgb = cv2.cvtColor(cleaned_bgr, cv2.COLOR_BGR2RGB)

    out_im = (
        Image.fromarray(np.dstack([cleaned_rgb, alpha]), "RGBA")
        if has_alpha
        else Image.fromarray(cleaned_rgb, "RGB")
    )
    dst_path.parent.mkdir(parents=True, exist_ok=True)
    save_kw: dict = {}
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
