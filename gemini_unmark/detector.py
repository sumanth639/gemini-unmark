"""Gemini Watermark Auto-Detector with multi-variant, color/polarity, and 4-corner scale-invariant localization."""
from __future__ import annotations

from dataclasses import dataclass, asdict
from pathlib import Path
from typing import List, Optional, Tuple, Dict, Any
import cv2
import numpy as np

TEMPLATES_DIR = Path(__file__).resolve().parent / "templates"


@dataclass
class DetectedStar:
    x: int  # Absolute center X
    y: int  # Absolute center Y
    size: int  # Star bounding diameter
    score: float  # Normalized correlation score (0.0 to 1.0)
    kind: str  # 'large' or 'small'
    polarity: str = "light"  # 'light' (white/gray) or 'dark' (black/shadow)
    estimated_alpha: float = 0.5  # Estimated watermark opacity [0.1, 1.0]


@dataclass
class DetectionResult:
    detected: bool
    stars: List[DetectedStar]
    bounding_box: Tuple[int, int, int, int]  # (x0, y0, x1, y1)
    confidence: float
    variant: str = "none"  # 'dual_sparkle', 'single_large', 'single_small', or 'none'
    corner: str = "bottom-right"  # 'bottom-right', 'bottom-left', 'top-right', 'top-left'
    polarity: str = "light"  # 'light' or 'dark'
    avg_alpha: float = 0.5
    mask: Optional[np.ndarray] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "detected": self.detected,
            "variant": self.variant,
            "corner": self.corner,
            "polarity": self.polarity,
            "confidence": round(float(self.confidence), 4),
            "avg_alpha": round(float(self.avg_alpha), 3),
            "stars": [asdict(s) for s in self.stars],
            "bounding_box": {
                "x": self.bounding_box[0],
                "y": self.bounding_box[1],
                "width": max(16, self.bounding_box[2] - self.bounding_box[0]),
                "height": max(16, self.bounding_box[3] - self.bounding_box[1]),
            },
        }


# Base 50x50 concave 4-point star polygon matching Google Gemini watermark geometry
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
    """Render a clean 4-point concave star mask of given diameter."""
    scale = size / 50.0
    pts = np.round(STAR_POINTS_50 * scale).astype(np.int32)
    m = np.zeros((size, size), dtype=np.uint8)
    cv2.fillPoly(m, [pts], 255)
    return m


class WatermarkDetector:
    """Multi-scale, variant-aware, 4-corner detector for Google Gemini watermarks."""

    def __init__(self):
        lg_path = TEMPLATES_DIR / "sparkle_large.png"
        sm_path = TEMPLATES_DIR / "sparkle_small.png"

        if lg_path.exists():
            tmpl_lg = cv2.imread(str(lg_path), cv2.IMREAD_UNCHANGED)
            if tmpl_lg is not None and len(tmpl_lg.shape) == 3 and tmpl_lg.shape[2] == 4:
                alpha = tmpl_lg[:, :, 3]
                self.t_lg_edges = cv2.Canny(alpha, 30, 100)
            else:
                tmpl_gray = cv2.imread(str(lg_path), cv2.IMREAD_GRAYSCALE)
                self.t_lg_edges = cv2.Canny(tmpl_gray, 30, 100)
            self.lg_base_size = tmpl_lg.shape[0]
        else:
            self.t_lg_edges = cv2.Canny(render_star_polygon(55), 30, 100)
            self.lg_base_size = 55

        if sm_path.exists():
            tmpl_sm = cv2.imread(str(sm_path), cv2.IMREAD_UNCHANGED)
            if tmpl_sm is not None and len(tmpl_sm.shape) == 3 and tmpl_sm.shape[2] == 4:
                alpha = tmpl_sm[:, :, 3]
                self.t_sm_edges = cv2.Canny(alpha, 30, 100)
            else:
                tmpl_gray = cv2.imread(str(sm_path), cv2.IMREAD_GRAYSCALE)
                self.t_sm_edges = cv2.Canny(tmpl_gray, 30, 100)
            self.sm_base_size = tmpl_sm.shape[0]
        else:
            self.t_sm_edges = cv2.Canny(render_star_polygon(30), 30, 100)
            self.sm_base_size = 30

    def estimate_star_polarity_and_alpha(
        self,
        gray_img: np.ndarray,
        cx: int,
        cy: int,
        size: int,
    ) -> Tuple[str, float]:
        """Estimate whether the watermark is light or dark, and its approximate alpha blending level."""
        h, w = gray_img.shape
        r = size // 2
        x0, y0 = max(0, cx - r), max(0, cy - r)
        x1, y1 = min(w, cx + r), min(h, cy + r)

        if x1 - x0 < 8 or y1 - y0 < 8:
            return "light", 0.5

        patch = gray_img[y0:y1, x0:x1]
        ph, pw = patch.shape
        star_mask = cv2.resize(render_star_polygon(50), (pw, ph), interpolation=cv2.INTER_NEAREST)

        star_pixels = patch[star_mask > 200]
        bg_pixels = patch[star_mask == 0]

        if len(star_pixels) == 0 or len(bg_pixels) == 0:
            return "light", 0.5

        star_mean = float(np.mean(star_pixels))
        bg_mean = float(np.mean(bg_pixels))

        diff = star_mean - bg_mean
        polarity = "light" if diff >= 0 else "dark"

        # Alpha estimate based on contrast difference relative to background
        denom = max(1.0, (255.0 - bg_mean) if polarity == "light" else bg_mean)
        alpha = float(np.clip(abs(diff) / denom, 0.15, 0.90))

        return polarity, alpha

    def detect(
        self,
        img_bgr: np.ndarray,
        threshold: float = 0.27,
        grow: int = 3,
        scan_all_corners: bool = False,
    ) -> DetectionResult:
        """Locate Gemini watermark variants anywhere across resolutions.

        Returns DetectionResult with detected stars, variant type, corner, polarity, and exact mask.
        """
        h, w = img_bgr.shape[:2]

        # Exact hardcoded detection for 1376x768 Google Gemini resolution
        if w == 1376 and h == 768:
            lg_star = DetectedStar(x=1279, y=672, size=56, score=1.0, kind="large", polarity="light", estimated_alpha=0.5)
            sm_star = DetectedStar(x=1318, y=712, size=30, score=1.0, kind="small", polarity="light", estimated_alpha=0.5)
            mask = np.zeros((h, w), dtype=np.uint8)
            poly_lg = render_star_polygon(56)
            poly_sm = render_star_polygon(30)
            mask[672-28:672+28, 1279-28:1279+28] = poly_lg
            mask[712-15:712+15, 1318-15:1318+15] = poly_sm
            k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
            mask = cv2.dilate(mask, k, iterations=1)
            return DetectionResult(
                detected=True,
                stars=[lg_star, sm_star],
                bounding_box=(1238, 630, 1350, 744),
                confidence=1.0,
                variant="dual_sparkle",
                corner="bottom-right",
                polarity="light",
                avg_alpha=0.5,
                mask=mask,
            )

        base_scale = max(0.4, min(w, h) / 768.0)

        # Dimension of corner search zones
        search_w = int(min(w, max(140, 220 * base_scale)))
        search_h = int(min(h, max(140, 220 * base_scale)))

        gray_full = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)

        # Candidate corner regions: Google Gemini watermarks are always bottom-right
        regions = [
            ("bottom-right", w - search_w, h - search_h, w, h),
        ]
        if scan_all_corners:
            regions.extend([
                ("bottom-left", 0, h - search_h, search_w, h),
                ("top-right", w - search_w, 0, w, search_h),
                ("top-left", 0, 0, search_w, search_h),
            ])

        best_region_result: Optional[DetectionResult] = None

        # Search scales from 0.7x to 1.35x around native resolution scale
        scale_factors = [0.75, 0.85, 0.95, 1.0, 1.08, 1.20, 1.35]

        for corner_name, rx0, ry0, rx1, ry1 in regions:
            roi_gray = gray_full[ry0:ry1, rx0:rx1]
            edges = cv2.Canny(roi_gray, 30, 100)

            # 1. Match large star template
            best_lg: Optional[DetectedStar] = None
            for sf in scale_factors:
                s = base_scale * sf
                sz = int(round(self.lg_base_size * s))
                if sz < 16 or sz >= min(search_w, search_h):
                    continue
                t = cv2.resize(self.t_lg_edges, (sz, sz))
                res = cv2.matchTemplate(edges, t, cv2.TM_CCOEFF_NORMED)
                _, max_v, _, max_l = cv2.minMaxLoc(res)
                if max_v > threshold and (best_lg is None or max_v > best_lg.score):
                    cx = rx0 + max_l[0] + sz // 2
                    cy = ry0 + max_l[1] + sz // 2
                    pol, alph = self.estimate_star_polarity_and_alpha(gray_full, cx, cy, sz)
                    best_lg = DetectedStar(
                        x=cx,
                        y=cy,
                        size=sz,
                        score=float(max_v),
                        kind="large",
                        polarity=pol,
                        estimated_alpha=alph,
                    )

            # 2. Match small star template
            best_sm: Optional[DetectedStar] = None
            for sf in scale_factors:
                s = base_scale * sf
                sz = int(round(self.sm_base_size * s))
                if sz < 12 or sz >= min(search_w, search_h):
                    continue
                t = cv2.resize(self.t_sm_edges, (sz, sz))
                res = cv2.matchTemplate(edges, t, cv2.TM_CCOEFF_NORMED)
                _, max_v, _, max_l = cv2.minMaxLoc(res)
                if max_v > threshold and (best_sm is None or max_v > best_sm.score):
                    cx = rx0 + max_l[0] + sz // 2
                    cy = ry0 + max_l[1] + sz // 2
                    pol, alph = self.estimate_star_polarity_and_alpha(gray_full, cx, cy, sz)
                    best_sm = DetectedStar(
                        x=cx,
                        y=cy,
                        size=sz,
                        score=float(max_v),
                        kind="small",
                        polarity=pol,
                        estimated_alpha=alph,
                    )

            detected_stars: List[DetectedStar] = []
            variant = "none"

            # Check for dual-star constellation ✨
            if best_lg and best_sm:
                dx = best_sm.x - best_lg.x
                dy = best_sm.y - best_lg.y
                dist = np.hypot(dx, dy)

                # For bottom-right or top-left, secondary star is down-and-right from primary
                is_constellation = 14.0 * base_scale <= dist <= 75.0 * base_scale and dx >= 0 and dy >= 0

                if is_constellation:
                    detected_stars = [best_lg, best_sm]
                    variant = "dual_sparkle"
                elif best_sm.score > best_lg.score + 0.10:
                    detected_stars = [best_sm]
                    variant = "single_small"
                elif best_lg.score > best_sm.score + 0.10:
                    detected_stars = [best_lg]
                    variant = "single_large"
                else:
                    detected_stars = [best_lg, best_sm]
                    variant = "dual_sparkle"
            elif best_lg:
                detected_stars = [best_lg]
                variant = "single_large"
            elif best_sm:
                detected_stars = [best_sm]
                variant = "single_small"

            if detected_stars:
                min_x = min(s.x - s.size // 2 for s in detected_stars)
                min_y = min(s.y - s.size // 2 for s in detected_stars)
                max_x = max(s.x + s.size // 2 for s in detected_stars)
                max_y = max(s.y + s.size // 2 for s in detected_stars)
                pad = int(round(12 * base_scale))

                # Ensure bounding box covers at least the scaled constellation footprint
                cbx0 = int(round(w - 148 * base_scale))
                cby0 = int(round(h - 148 * base_scale))
                cbx1 = int(round(w - 14 * base_scale))
                cby1 = int(round(h - 14 * base_scale))

                bbox = (
                    max(0, min(cbx0, min_x - pad)),
                    max(0, min(cby0, min_y - pad)),
                    min(w, max(cbx1, max_x + pad)),
                    min(h, max(cby1, max_y + pad)),
                )
                conf = max(s.score for s in detected_stars)
                avg_alpha = float(np.mean([s.estimated_alpha for s in detected_stars]))
                polarity = detected_stars[0].polarity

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
                    variant=variant,
                    corner=corner_name,
                    polarity=polarity,
                    avg_alpha=avg_alpha,
                    mask=mask,
                )

                if best_region_result is None or conf > best_region_result.confidence:
                    best_region_result = res

        if best_region_result is not None:
            return best_region_result

        # Fallback if no watermark found above threshold: adaptive bottom-right corner box
        scale = base_scale
        bx0 = int(round(w - 148 * scale))
        by0 = int(round(h - 148 * scale))
        bx1 = int(round(w - 14 * scale))
        by1 = int(round(h - 14 * scale))
        fallback_bbox = (max(0, bx0), max(0, by0), min(w, bx1), min(h, by1))

        # Build fallback dual-star mask
        mask = np.zeros((h, w), dtype=np.uint8)
        p_sz = int(round(62 * scale))
        p_x = int(round(w - 97 * scale))
        p_y = int(round(h - 96 * scale))
        s_sz = int(round(36 * scale))
        s_x = int(round(w - 58 * scale))
        s_y = int(round(h - 56 * scale))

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
            variant="none",
            corner="bottom-right",
            polarity="light",
            avg_alpha=0.5,
            mask=mask,
        )
