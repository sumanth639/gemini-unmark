"""Hybrid Watermark Restorer: reverse-alpha blending + LaMa neural inpainting.

Pipeline (per request spec):
  Input image
      ↓
  WatermarkDetector   → DetectionResult (mask, alpha_mask, bounding_box)
      ↓
  Validation          → reject low-confidence detections
      ↓
  Reverse-alpha       → recover original pixels using verified per-pixel opacity
      ↓
  LaMa fallback       → neural synthesis only on pixels that alpha-inversion cannot handle
      ↓
  Output image        (pixels outside the repair region are 100% untouched)

Reverse-alpha formula (floating-point, per-channel, per-pixel):
    B = (C - alpha * W) / (1 - alpha)

Where:
  C     = observed pixel (float32 [0,255])
  W     = watermark colour (255,255,255 for light; 0,0,0 for dark)
  alpha = per-pixel opacity from verified 48x48 reference mask, scaled to detected size
  B     = estimated original background pixel
"""
from __future__ import annotations

from typing import Optional, Tuple
import cv2
import numpy as np

from .detector import WatermarkDetector, DetectionResult, render_star_polygon
from .lama import LamaInpainter

# Minimum confidence for the reverse-alpha path; below this only LaMa is used.
REVERSE_ALPHA_MIN_CONFIDENCE = 0.22

# Maximum alpha value that makes the inverse numerically stable
# (alpha = 78/255 ≈ 0.306 from the reference; allow up to 0.80 before clamping)
ALPHA_STABLE_MAX = 0.80


class HybridRestorer:
    """Intelligent restoration engine: reverse-alpha first, LaMa for the rest."""

    def __init__(self, inpainter: Optional[LamaInpainter] = None):
        self.detector  = WatermarkDetector()
        self.inpainter = inpainter if inpainter is not None else LamaInpainter()

    # ------------------------------------------------------------------
    def restore_reverse_alpha(
        self,
        img_bgr: np.ndarray,
        detection: DetectionResult,
    ) -> np.ndarray:
        """
        Mathematically reconstruct background pixels via reverse-alpha blending.

        Uses the verified per-pixel opacity mask scaled to the detected sparkle
        size.  Only modifies pixels inside the detected bounding box.

        Returns the restored image (uint8 BGR).
        """
        h, w    = img_bgr.shape[:2]
        output  = img_bgr.astype(np.float32)

        # Use the detector's pre-built alpha_mask (float32, [0,1], full image)
        if detection.alpha_mask is not None:
            alpha_map = detection.alpha_mask.astype(np.float32)
        else:
            # Graceful fallback if alpha_mask is absent
            alpha_map = np.zeros((h, w), dtype=np.float32)

        active = alpha_map > 0.005
        if not np.any(active):
            return img_bgr.copy()

        W_color = (
            np.array([255.0, 255.0, 255.0], dtype=np.float32)
            if detection.polarity == "light"
            else np.array([0.0, 0.0, 0.0], dtype=np.float32)
        )

        # Clamp alpha so the inverse remains numerically stable
        a3d   = np.clip(alpha_map[..., None], 0.0, ALPHA_STABLE_MAX)
        denom = np.maximum(1.0 - ALPHA_STABLE_MAX, 1.0 - a3d)  # prevent div/0

        # Apply reverse-alpha only where mask is active
        active3 = active[..., None]
        unmixed = np.where(
            active3,
            np.clip((output - a3d * W_color) / denom, 0.0, 255.0),
            output,
        )

        return np.clip(unmixed, 0, 255).astype(np.uint8)

    # ------------------------------------------------------------------
    def restore(
        self,
        img_bgr: np.ndarray,
        detection: Optional[DetectionResult] = None,
        grow: int = 3,
        tone: int = 0,
        mode: str = "hybrid",
        auto_detect: bool = True,
    ) -> Tuple[np.ndarray, DetectionResult]:
        """
        Restore image removing the Gemini sparkle watermark.

        Parameters
        ----------
        detection   Pre-computed DetectionResult to reuse (avoids double detection).
                    If None and auto_detect=True, detection is performed here.
        mode        'hybrid'        → reverse-alpha then LaMa on remainder
                    'lama'          → LaMa only
                    'reverse_alpha' → reverse-alpha only (fastest)
        """
        h, w = img_bgr.shape[:2]

        # 1. Detection ─────────────────────────────────────────────────────────
        if detection is None:
            if auto_detect:
                detection = self.detector.detect(img_bgr, grow=grow)
            else:
                # Return unchanged if no detection info available
                fb = DetectionResult(
                    detected=False, stars=[],
                    bounding_box=(0, 0, w, h), confidence=0.0,
                )
                return img_bgr.copy(), fb

        # 2. Choose restoration path ──────────────────────────────────────────
        can_reverse_alpha = (
            detection.detected
            and detection.confidence >= REVERSE_ALPHA_MIN_CONFIDENCE
            and detection.alpha_mask is not None
        )

        if mode == "reverse_alpha":
            if can_reverse_alpha:
                cleaned = self.restore_reverse_alpha(img_bgr, detection)
            else:
                cleaned = img_bgr.copy()
            return cleaned, detection

        if mode == "lama":
            mask = detection.mask if detection.mask is not None else None
            cleaned = self.inpainter.inpaint_with_mask(
                img_bgr,
                mask=mask,
                bounding_box=detection.bounding_box,
                grow=grow,
                tone=tone,
            )
            return cleaned, detection

        # Hybrid (default) ────────────────────────────────────────────────────
        if can_reverse_alpha:
            # Step A: reverse-alpha on the semi-transparent sparkle area
            after_alpha = self.restore_reverse_alpha(img_bgr, detection)

            # Step B: LaMa on the binary mask (core sparkle that remains)
            mask = detection.mask
            cleaned = self.inpainter.inpaint_with_mask(
                after_alpha,
                mask=mask,
                bounding_box=detection.bounding_box,
                grow=grow,
                tone=tone,
            )
        else:
            # Confidence too low for reverse-alpha; use LaMa only
            mask = detection.mask
            cleaned = self.inpainter.inpaint_with_mask(
                img_bgr,
                mask=mask,
                bounding_box=detection.bounding_box,
                grow=grow,
                tone=tone,
            )

        # Apply tone shift if requested
        if tone != 0:
            factor  = max(0.2, min(2.5, 1.0 + tone / 100.0))
            if detection.mask is not None:
                region  = detection.mask > 0
                region3 = region[..., None]
                cleaned = np.where(
                    region3,
                    np.clip(cleaned.astype(np.float32) * factor, 0, 255).astype(np.uint8),
                    cleaned,
                )

        return cleaned, detection
