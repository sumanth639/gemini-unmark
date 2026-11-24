"""Intelligent Watermark Restorer: Hybrid Reverse Alpha Blending & Neural LaMa Inpainting."""
from __future__ import annotations

from typing import Optional, Tuple
import cv2
import numpy as np

from .detector import WatermarkDetector, DetectionResult, render_star_polygon
from .lama import LamaInpainter, DEFAULT_BOX


class HybridRestorer:
    """Intelligent restoration engine combining mathematical reverse alpha blending and LaMa neural inpainting."""

    def __init__(self, inpainter: Optional[LamaInpainter] = None):
        self.detector = WatermarkDetector()
        self.inpainter = inpainter if inpainter is not None else LamaInpainter()

    def restore_reverse_alpha(
        self,
        img_bgr: np.ndarray,
        detection: DetectionResult,
        feather_radius: int = 2,
    ) -> np.ndarray:
        """Mathematically reconstruct underlying pixels via reverse alpha blending.

        Formula: I_0(x, y) = (I_obs(x, y) - alpha(x, y) * W) / (1 - alpha(x, y))
        This recovers authentic original background textures with 0 generative hallucination.
        """
        if not detection.stars:
            return img_bgr.copy()

        h, w = img_bgr.shape[:2]
        output = img_bgr.copy().astype(np.float32)

        # Build continuous alpha map across all detected stars
        alpha_map = np.zeros((h, w), dtype=np.float32)

        for star in detection.stars:
            sz = star.size
            r = sz // 2
            sx0 = max(0, star.x - r)
            sy0 = max(0, star.y - r)
            sx1 = min(w, star.x + r)
            sy1 = min(h, star.y + r)

            sw = sx1 - sx0
            sh = sy1 - sy0
            if sw <= 0 or sh <= 0:
                continue

            star_poly = render_star_polygon(sz).astype(np.float32) / 255.0
            star_poly = cv2.resize(star_poly, (sw, sh), interpolation=cv2.INTER_LINEAR)

            # Anti-aliased feathering on star contour
            star_soft = cv2.GaussianBlur(star_poly, (3, 3), 0)

            # Scale by estimated watermark opacity
            target_alpha = max(0.15, min(0.65, star.estimated_alpha))
            star_alpha = star_soft * target_alpha

            alpha_map[sy0:sy1, sx0:sx1] = np.maximum(
                alpha_map[sy0:sy1, sx0:sx1], star_alpha
            )

        # Only process regions where alpha is active
        active_indices = alpha_map > 0.02
        if not np.any(active_indices):
            return img_bgr.copy()

        # Watermark color based on polarity (light / dark)
        if detection.polarity == "light":
            W_color = np.array([255.0, 255.0, 255.0], dtype=np.float32)
        else:
            W_color = np.array([0.0, 0.0, 0.0], dtype=np.float32)

        a3d = np.clip(alpha_map[..., None], 0.0, 0.70)  # Cap alpha to prevent division-by-zero noise
        denom = np.maximum(0.20, 1.0 - a3d)

        # Reverse alpha formula
        unmixed = (output - a3d * W_color) / denom
        unmixed = np.clip(unmixed, 0.0, 255.0)

        # Smooth boundary compositing
        weight = np.clip(alpha_map[..., None] / 0.15, 0.0, 1.0)
        output = unmixed * weight + output * (1.0 - weight)

        return np.clip(output, 0, 255).astype(np.uint8)

    def restore(
        self,
        img_bgr: np.ndarray,
        box: Optional[Tuple[int, int, int, int]] = None,
        grow: int = 3,
        tone: int = 0,
        mode: str = "hybrid",  # 'hybrid', 'lama', or 'reverse_alpha'
        auto_detect: bool = True,
    ) -> Tuple[np.ndarray, DetectionResult]:
        """Restore image with original quality preservation (pixels outside repair zone are 100% untouched).

        mode:
          - 'hybrid': reverse alpha blending for authentic texture recovery + LaMa neural inpainting for deep synthesis
          - 'lama': pure LaMa neural inpainting with exact detected shape mask
          - 'reverse_alpha': pure mathematical unmixing
        """
        h, w = img_bgr.shape[:2]

        # 1. Automatic variant, scale, position, and color detection
        if auto_detect and (box is None or box == DEFAULT_BOX):
            det = self.detector.detect(img_bgr, grow=grow)
        elif box is not None:
            # Custom box supplied by user
            x0, y0, x1, y1 = box
            det = DetectionResult(
                detected=True,
                stars=[],
                bounding_box=box,
                confidence=1.0,
                variant="custom",
                corner="custom",
            )
        else:
            det = self.detector.detect(img_bgr, grow=grow)

        # 2. Execute selected restoration mode
        if mode == "reverse_alpha" and det.detected and det.stars:
            cleaned = self.restore_reverse_alpha(img_bgr, det)
            return cleaned, det

        if mode == "hybrid" and det.detected and det.stars:
            # Step A: Apply reverse alpha blending to unmix translucent edges
            pre_unmixed = self.restore_reverse_alpha(img_bgr, det)

            # Step B: Apply LaMa neural synthesis on core with exact mask
            cleaned = self.inpainter.inpaint(
                pre_unmixed,
                box=det.bounding_box,
                grow=grow,
                tone=tone,
                auto_detect=False,
            )
            return cleaned, det

        # Default / Fallback: LaMa neural synthesis
        cleaned = self.inpainter.inpaint(
            img_bgr,
            box=det.bounding_box if det.detected else (box or DEFAULT_BOX),
            grow=grow,
            tone=tone,
            auto_detect=False,
        )
        return cleaned, det
