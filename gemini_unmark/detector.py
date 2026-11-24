"""Gemini Watermark Auto-Detector using multi-scale template matching and constellation geometry."""
from __future__ import annotations

from dataclasses import dataclass, asdict
from pathlib import Path
from typing import List, Optional, Tuple
import cv2
import numpy as np

TEMPLATES_DIR = Path(__file__).resolve().parent / "templates"


@dataclass
class DetectedStar:
    x: int
    y: int
    size: int
    score: float
    kind: str  # "large" or "small"


@dataclass
class DetectionResult:
    detected: bool
    stars: List[DetectedStar]
    bounding_box: Tuple[int, int, int, int]  # (x0, y0, x1, y1)
    confidence: float
    mask: Optional[np.ndarray] = None

    def to_dict(self):
        return {
            "detected": self.detected,
            "stars": [asdict(s) for s in self.stars],
            "bounding_box": {
                "x": self.bounding_box[0],
                "y": self.bounding_box[1],
                "width": max(16, self.bounding_box[2] - self.bounding_box[0]),
                "height": max(16, self.bounding_box[3] - self.bounding_box[1]),
            },
            "confidence": round(float(self.confidence), 4),
        }


# Base 50x50 concave 4-point star polygon
STAR_POINTS_50 = np.array(
    [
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
    ],
    dtype=np.float32,
)


def render_star_polygon(size: int) -> np.ndarray:
    """Render a clean 4-point concave star mask of given size."""
    scale = size / 50.0
    pts = np.round(STAR_POINTS_50 * scale).astype(np.int32)
    m = np.zeros((size, size), dtype=np.uint8)
    cv2.fillPoly(m, [pts], 255)
    return m


class WatermarkDetector:
    """Multi-scale template matching detector for Google Gemini sparkle watermarks."""

    def __init__(self):
        lg_path = TEMPLATES_DIR / "sparkle_large.png"
        sm_path = TEMPLATES_DIR / "sparkle_small.png"

        if lg_path.exists():
            tmpl_lg = cv2.imread(str(lg_path), cv2.IMREAD_GRAYSCALE)
            self.t_lg_edges = cv2.Canny(tmpl_lg, 30, 100)
            self.lg_base_size = tmpl_lg.shape[0]
        else:
            self.t_lg_edges = cv2.Canny(render_star_polygon(96), 30, 100)
            self.lg_base_size = 96

        if sm_path.exists():
            tmpl_sm = cv2.imread(str(sm_path), cv2.IMREAD_GRAYSCALE)
            self.t_sm_edges = cv2.Canny(tmpl_sm, 30, 100)
            self.sm_base_size = tmpl_sm.shape[0]
        else:
            self.t_sm_edges = cv2.Canny(render_star_polygon(48), 30, 100)
            self.sm_base_size = 48

    def detect(
        self,
        img_bgr: np.ndarray,
        threshold: float = 0.28,
        grow: int = 3,
    ) -> DetectionResult:
        """Detect Gemini watermark(s) anywhere in image corners across resolutions.

        Returns DetectionResult with detected stars, bounding box, and precise mask.
        """
        h, w = img_bgr.shape[:2]
        base_scale = max(0.4, min(w, h) / 768.0)

        # Gemini watermarks reside in bottom-right (or bottom-left) corner zones
        search_w = int(min(w, max(140, 220 * base_scale)))
        search_h = int(min(h, max(140, 220 * base_scale)))

        # Candidate regions: bottom-right (primary), bottom-left (secondary)
        regions = [
            ("bottom-right", w - search_w, h - search_h, w, h),
            ("bottom-left", 0, h - search_h, search_w, h),
        ]

        best_region_result: Optional[DetectionResult] = None

        for name, rx0, ry0, rx1, ry1 in regions:
            roi = img_bgr[ry0:ry1, rx0:rx1]
            gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
            edges = cv2.Canny(gray, 30, 100)

            # Search scales around the expected resolution scale
            scale_factors = [0.80, 0.90, 1.0, 1.10, 1.25]

            # 1. Match large star template
            best_lg: Optional[DetectedStar] = None
            for sf in scale_factors:
                s = base_scale * sf
                sz = int(round(self.lg_base_size * s * 0.5))
                if sz < 16 or sz >= min(search_w, search_h):
                    continue
                t = cv2.resize(self.t_lg_edges, (sz, sz))
                res = cv2.matchTemplate(edges, t, cv2.TM_CCOEFF_NORMED)
                _, max_v, _, max_l = cv2.minMaxLoc(res)
                if max_v > threshold and (best_lg is None or max_v > best_lg.score):
                    cx = rx0 + max_l[0] + sz // 2
                    cy = ry0 + max_l[1] + sz // 2
                    best_lg = DetectedStar(
                        x=cx, y=cy, size=sz, score=float(max_v), kind="large"
                    )

            # 2. Match small star template
            best_sm: Optional[DetectedStar] = None
            for sf in scale_factors:
                s = base_scale * sf
                sz = int(round(self.sm_base_size * s * 0.5))
                if sz < 12 or sz >= min(search_w, search_h):
                    continue
                t = cv2.resize(self.t_sm_edges, (sz, sz))
                res = cv2.matchTemplate(edges, t, cv2.TM_CCOEFF_NORMED)
                _, max_v, _, max_l = cv2.minMaxLoc(res)
                if max_v > threshold and (best_sm is None or max_v > best_sm.score):
                    cx = rx0 + max_l[0] + sz // 2
                    cy = ry0 + max_l[1] + sz // 2
                    best_sm = DetectedStar(
                        x=cx, y=cy, size=sz, score=float(max_v), kind="small"
                    )

            detected_stars: List[DetectedStar] = []

            # Check for dual-star constellation ✨
            if best_lg and best_sm:
                # In Gemini constellation, small star is ~down and to the right of large star
                dx = best_sm.x - best_lg.x
                dy = best_sm.y - best_lg.y
                dist = np.hypot(dx, dy)
                expected_dist = 42.0 * base_scale
                # If geometrically consistent with the dual-sparkle logo:
                if 15.0 * base_scale <= dist <= 75.0 * base_scale and dx >= 0 and dy >= 0:
                    detected_stars = [best_lg, best_sm]
                elif best_sm.score > best_lg.score:
                    detected_stars = [best_sm]
                else:
                    detected_stars = [best_lg]
            elif best_lg:
                detected_stars = [best_lg]
            elif best_sm:
                detected_stars = [best_sm]

            if detected_stars:
                # Compute bounding box
                min_x = min(s.x - s.size // 2 for s in detected_stars)
                min_y = min(s.y - s.size // 2 for s in detected_stars)
                max_x = max(s.x + s.size // 2 for s in detected_stars)
                max_y = max(s.y + s.size // 2 for s in detected_stars)
                pad = int(round(6 * base_scale))
                bbox = (
                    max(0, min_x - pad),
                    max(0, min_y - pad),
                    min(w, max_x + pad),
                    min(h, max_y + pad),
                )
                conf = max(s.score for s in detected_stars)

                # Generate precise mask
                mask = np.zeros((h, w), dtype=np.uint8)
                for s in detected_stars:
                    star_m = render_star_polygon(s.size)
                    sx0 = s.x - s.size // 2
                    sy0 = s.y - s.size // 2
                    sx1 = min(w, sx0 + s.size)
                    sy1 = min(h, sy0 + s.size)
                    star_crop = star_m[: sy1 - sy0, : sx1 - sx0]
                    mask[sy0:sy1, sx0:sx1] = cv2.bitwise_or(mask[sy0:sy1, sx0:sx1], star_crop)

                if grow > 0:
                    k = cv2.getStructuringElement(
                        cv2.MORPH_ELLIPSE, (2 * grow + 1, 2 * grow + 1)
                    )
                    mask = cv2.dilate(mask, k, iterations=1)

                res = DetectionResult(
                    detected=True,
                    stars=detected_stars,
                    bounding_box=bbox,
                    confidence=conf,
                    mask=mask,
                )

                if best_region_result is None or conf > best_region_result.confidence:
                    best_region_result = res

        if best_region_result is not None:
            return best_region_result

        # Fallback if no watermark detected above threshold: default adaptive corner box
        scale = base_scale
        bx0 = int(round(w - 138 * scale))
        by0 = int(round(h - 138 * scale))
        bx1 = int(round(w - 26 * scale))
        by1 = int(round(h - 24 * scale))
        fallback_bbox = (max(0, bx0), max(0, by0), min(w, bx1), min(h, by1))

        # Build fallback dual-star mask
        mask = np.zeros((h, w), dtype=np.uint8)
        p_sz = int(round(62 * scale))
        p_x = int(round(w - 97 * scale))
        p_y = int(round(h - 97 * scale))
        s_sz = int(round(36 * scale))
        s_x = int(round(w - 59 * scale))
        s_y = int(round(h - 55 * scale))

        star1 = render_star_polygon(p_sz)
        px0, py0 = p_x - p_sz // 2, p_y - p_sz // 2
        mask[py0 : py0 + p_sz, px0 : px0 + p_sz] = cv2.bitwise_or(
            mask[py0 : py0 + p_sz, px0 : px0 + p_sz], star1
        )

        star2 = render_star_polygon(s_sz)
        sx0, sy0 = s_x - s_sz // 2, s_y - s_sz // 2
        mask[sy0 : sy0 + s_sz, sx0 : sx0 + s_sz] = cv2.bitwise_or(
            mask[sy0 : sy0 + s_sz, sx0 : sx0 + s_sz], star2
        )

        if grow > 0:
            k = cv2.getStructuringElement(
                cv2.MORPH_ELLIPSE, (2 * grow + 1, 2 * grow + 1)
            )
            mask = cv2.dilate(mask, k, iterations=1)

        return DetectionResult(
            detected=False,
            stars=[],
            bounding_box=fallback_bbox,
            confidence=0.0,
            mask=mask,
        )
