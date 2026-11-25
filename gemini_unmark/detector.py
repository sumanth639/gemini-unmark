"""Gemini Watermark Auto-Detector — resolution-independent, multi-scale Canny template matching.

No hardcoded resolution branches.  Every image goes through the same detection pipeline.
Detection template  = geometric edge shape (for locating the sparkle).
Opacity mask        = gemini_sparkle_alpha.png (per-pixel verified opacity, 48x48).
"""
from __future__ import annotations

from dataclasses import dataclass, asdict
from pathlib import Path
from typing import List, Optional, Tuple, Dict, Any
import cv2
import numpy as np

TEMPLATES_DIR = Path(__file__).resolve().parent / "templates"

# Reference dimensions of the verified sparkle asset (1408x768 Gemini image)
REF_SPARKLE_SIZE = 48          # pixels (the extracted sparkle bounding box)
REF_IMAGE_SHORT  = 768         # short-side of reference image
# In the reference 1408x768 image the dual sparkle bounding box occupies ~114px wide.
# Primary star ≈ 48px, secondary ≈ 24px, gap ≈ ~40% of primary size.
REF_SECONDARY_RATIO = 0.5      # secondary star diameter / primary star diameter


@dataclass
class DetectedStar:
    x: int            # Absolute center X in full image
    y: int            # Absolute center Y in full image
    size: int         # Star bounding diameter in pixels
    score: float      # Normalised correlation score [0, 1]
    kind: str         # 'large' or 'small'
    polarity: str = "light"          # 'light' or 'dark'
    estimated_alpha: float = 0.30    # Estimated watermark opacity [0.0, 1.0]


@dataclass
class DetectionResult:
    detected: bool
    stars: List[DetectedStar]
    bounding_box: Tuple[int, int, int, int]   # (x0, y0, x1, y1) in full image
    confidence: float
    detected_scale: float = 1.0              # scale relative to REF_SPARKLE_SIZE
    variant: str = "none"                    # 'dual_sparkle' | 'single_large' | 'single_small' | 'none'
    corner: str = "bottom-right"
    polarity: str = "light"
    avg_alpha: float = 0.30
    mask: Optional[np.ndarray] = None        # uint8 binary inpaint mask (full image dims)
    alpha_mask: Optional[np.ndarray] = None  # float32 per-pixel opacity map (full image dims)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "detected":        self.detected,
            "variant":         self.variant,
            "corner":          self.corner,
            "polarity":        self.polarity,
            "confidence":      round(float(self.confidence), 4),
            "avg_alpha":       round(float(self.avg_alpha), 3),
            "detected_scale":  round(float(self.detected_scale), 4),
            "stars":           [asdict(s) for s in self.stars],
            "bounding_box": {
                "x":      self.bounding_box[0],
                "y":      self.bounding_box[1],
                "width":  max(16, self.bounding_box[2] - self.bounding_box[0]),
                "height": max(16, self.bounding_box[3] - self.bounding_box[1]),
            },
        }


# ---------------------------------------------------------------------------
# Geometric star polygon (used only for detection template when image files are
# absent, and for binary inpaint-mask generation inside the restorer).
# ---------------------------------------------------------------------------
STAR_POINTS_50 = np.array(
    [
        [25.0,  0.0], [28.0, 11.0], [36.0, 19.0], [50.0, 25.0],
        [36.0, 31.0], [28.0, 39.0], [25.0, 50.0], [22.0, 39.0],
        [14.0, 31.0], [ 0.0, 25.0], [14.0, 19.0], [22.0, 11.0],
    ],
    dtype=np.float32,
)


def render_star_polygon(size: int) -> np.ndarray:
    """Render a clean 4-point concave star binary mask of given diameter."""
    scale = size / 50.0
    pts   = np.round(STAR_POINTS_50 * scale).astype(np.int32)
    m     = np.zeros((size, size), dtype=np.uint8)
    cv2.fillPoly(m, [pts], 255)
    return m


def _load_alpha_mask_48() -> np.ndarray:
    """Load the verified 48x48 per-pixel opacity mask (float32, range [0,1])."""
    p = TEMPLATES_DIR / "gemini_sparkle_alpha.png"
    if p.exists():
        img = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
        if img is not None and img.shape == (48, 48):
            return img.astype(np.float32) / 255.0
    # Fallback: synthesise from star polygon scaled to max alpha 78/255
    poly = render_star_polygon(48).astype(np.float32) / 255.0
    return poly * (78.0 / 255.0)


def _make_detection_edge_template(size: int = 48) -> np.ndarray:
    """
    Build edge template for detection from gemini_sparkle_alpha.png (preferred)
    or fall back to geometric polygon.  Returns Canny edge image at given size.
    """
    p = TEMPLATES_DIR / "gemini_sparkle_alpha.png"
    if p.exists():
        img = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
        if img is not None:
            resized = cv2.resize(img, (size, size), interpolation=cv2.INTER_LANCZOS4)
            return cv2.Canny(resized, 20, 80)
    poly = render_star_polygon(size)
    return cv2.Canny(poly, 20, 80)


# ---------------------------------------------------------------------------
# WatermarkDetector
# ---------------------------------------------------------------------------

class WatermarkDetector:
    """
    Resolution-independent Gemini sparkle watermark detector.

    Detection uses Canny edge template matching at multiple scales in the
    bottom-right quadrant of the image.  No resolution is special-cased.

    After detection:
    - `result.mask`       = uint8 binary inpaint mask  (full image, 0/255)
    - `result.alpha_mask` = float32 per-pixel opacity   (full image, [0,1])
    """

    def __init__(self):
        # Build edge templates at the reference size (48 px).
        # They will be scaled at detection time.
        self._edge_tpl_48 = _make_detection_edge_template(48)
        self._alpha_ref   = _load_alpha_mask_48()   # (48,48) float32
        self._ref_size    = REF_SPARKLE_SIZE         # 48 px

    # ------------------------------------------------------------------
    def _estimate_polarity_and_alpha(
        self,
        gray: np.ndarray,
        cx: int,
        cy: int,
        sz: int,
    ) -> Tuple[str, float]:
        """Estimate light/dark polarity and approximate per-patch opacity."""
        h, w  = gray.shape
        r     = max(1, sz // 2)
        x0, y0 = max(0, cx - r), max(0, cy - r)
        x1, y1 = min(w, cx + r), min(h, cy + r)
        if x1 - x0 < 6 or y1 - y0 < 6:
            return "light", 0.30

        patch      = gray[y0:y1, x0:x1]
        ph, pw     = patch.shape
        star_mask  = cv2.resize(render_star_polygon(50), (pw, ph),
                                interpolation=cv2.INTER_NEAREST)
        star_px    = patch[star_mask > 200].astype(float)
        bg_px      = patch[star_mask == 0].astype(float)

        if len(star_px) == 0 or len(bg_px) == 0:
            return "light", 0.30

        s_mean = star_px.mean()
        b_mean = bg_px.mean()
        diff   = s_mean - b_mean
        polarity = "light" if diff >= 0 else "dark"
        denom    = max(1.0, (255.0 - b_mean) if polarity == "light" else b_mean)
        alpha    = float(np.clip(abs(diff) / denom, 0.05, 0.85))
        return polarity, alpha

    # ------------------------------------------------------------------
    def _build_scaled_alpha_map(
        self,
        h: int,
        w: int,
        star: DetectedStar,
    ) -> np.ndarray:
        """
        Scale the verified 48x48 opacity reference to `star.size` and place it
        at the star's center in a full-image float32 alpha map.
        """
        sz  = star.size
        ref = cv2.resize(self._alpha_ref, (sz, sz), interpolation=cv2.INTER_LANCZOS4)

        # re-normalise so max alpha = estimated_alpha (clamp to [0.05, 0.85])
        ref_max = ref.max()
        if ref_max > 1e-6:
            target_max = max(0.05, min(0.85, star.estimated_alpha))
            ref = ref * (target_max / ref_max)

        alpha_map = np.zeros((h, w), dtype=np.float32)
        r  = sz // 2
        sx0 = max(0, star.x - r);  sy0 = max(0, star.y - r)
        sx1 = min(w, star.x + r);  sy1 = min(h, star.y + r)
        sw, sh = sx1 - sx0, sy1 - sy0
        if sw > 0 and sh > 0:
            patch = ref[: sy1 - sy0, : sx1 - sx0]
            alpha_map[sy0:sy1, sx0:sx1] = np.maximum(
                alpha_map[sy0:sy1, sx0:sx1], patch
            )
        return alpha_map

    # ------------------------------------------------------------------
    def _build_binary_mask(
        self,
        h: int,
        w: int,
        stars: List[DetectedStar],
        grow: int = 3,
    ) -> np.ndarray:
        """Binary uint8 inpaint mask from detected star list."""
        mask = np.zeros((h, w), dtype=np.uint8)
        for s in stars:
            poly = render_star_polygon(s.size)
            r    = s.size // 2
            sx0  = max(0, s.x - r);  sy0 = max(0, s.y - r)
            sx1  = min(w, s.x + r);  sy1 = min(h, s.y + r)
            sc   = poly[: sy1 - sy0, : sx1 - sx0]
            mask[sy0:sy1, sx0:sx1] = cv2.bitwise_or(
                mask[sy0:sy1, sx0:sx1], sc
            )
        if grow > 0:
            k = cv2.getStructuringElement(
                cv2.MORPH_ELLIPSE, (2 * grow + 1, 2 * grow + 1)
            )
            mask = cv2.dilate(mask, k)
        return mask

    # ------------------------------------------------------------------
    def detect(
        self,
        img_bgr: np.ndarray,
        threshold: float = 0.25,
        grow: int = 3,
        scan_all_corners: bool = False,
    ) -> DetectionResult:
        """
        Locate the Gemini sparkle watermark in `img_bgr` at any resolution.

        Returns DetectionResult with:
        - mask          uint8 binary inpaint mask (full image dims)
        - alpha_mask    float32 per-pixel opacity  (full image dims)
        - detected_scale  estimated scale relative to REF_SPARKLE_SIZE (48 px)
        """
        h, w    = img_bgr.shape[:2]
        gray    = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)

        # Scale expected watermark size proportional to image short-side
        base_scale  = max(0.4, min(w, h) / float(REF_IMAGE_SHORT))

        # Search zone size (bottom-right quadrant, ~220px scaled)
        sz_zone = int(min(w, h) * 0.30)
        sz_zone = max(120, min(sz_zone, 400))

        regions = [("bottom-right", w - sz_zone, h - sz_zone, w, h)]
        if scan_all_corners:
            regions += [
                ("bottom-left",  0,            h - sz_zone, sz_zone, h),
                ("top-right",    w - sz_zone,  0,           w,       sz_zone),
                ("top-left",     0,            0,           sz_zone, sz_zone),
            ]

        # Multi-scale search factors
        scale_factors = [0.70, 0.80, 0.90, 1.00, 1.10, 1.20, 1.35, 1.50]

        best_result: Optional[DetectionResult] = None

        for corner_name, rx0, ry0, rx1, ry1 in regions:
            roi   = gray[ry0:ry1, rx0:rx1]
            edges = cv2.Canny(roi, 25, 90)

            best_lg: Optional[DetectedStar] = None
            best_sm: Optional[DetectedStar] = None

            for sf in scale_factors:
                # Primary (large) star at scale s * REF_SPARKLE_SIZE
                s    = base_scale * sf
                sz_l = int(round(self._ref_size * s))
                if sz_l < 12 or sz_l >= min(rx1 - rx0, ry1 - ry0):
                    continue

                t_l = cv2.resize(self._edge_tpl_48, (sz_l, sz_l),
                                 interpolation=cv2.INTER_LANCZOS4)
                res = cv2.matchTemplate(edges, t_l, cv2.TM_CCOEFF_NORMED)
                _, max_v, _, max_loc = cv2.minMaxLoc(res)

                if max_v > threshold and (best_lg is None or max_v > best_lg.score):
                    cx = rx0 + max_loc[0] + sz_l // 2
                    cy = ry0 + max_loc[1] + sz_l // 2
                    pol, alph = self._estimate_polarity_and_alpha(gray, cx, cy, sz_l)
                    best_lg = DetectedStar(
                        x=cx, y=cy, size=sz_l,
                        score=float(max_v), kind="large",
                        polarity=pol, estimated_alpha=alph,
                    )

                # Secondary (small) star — roughly half the primary size
                sz_s = max(8, int(round(sz_l * REF_SECONDARY_RATIO)))
                if sz_s >= min(rx1 - rx0, ry1 - ry0):
                    continue
                t_s  = cv2.resize(self._edge_tpl_48, (sz_s, sz_s),
                                  interpolation=cv2.INTER_LANCZOS4)
                res_s = cv2.matchTemplate(edges, t_s, cv2.TM_CCOEFF_NORMED)
                _, max_vs, _, max_locs = cv2.minMaxLoc(res_s)

                if max_vs > threshold and (best_sm is None or max_vs > best_sm.score):
                    cxs = rx0 + max_locs[0] + sz_s // 2
                    cys = ry0 + max_locs[1] + sz_s // 2
                    pols, alphs = self._estimate_polarity_and_alpha(gray, cxs, cys, sz_s)
                    best_sm = DetectedStar(
                        x=cxs, y=cys, size=sz_s,
                        score=float(max_vs), kind="small",
                        polarity=pols, estimated_alpha=alphs,
                    )

            # ── Classify variant ──────────────────────────────────────────────
            def _is_reliable_star(s: Optional[DetectedStar]) -> bool:
                if s is None:
                    return False
                if s.polarity == "dark":
                    # Dark textures (cobblestone, shadows) must have high confidence
                    return s.score >= 0.55 and s.estimated_alpha >= 0.15
                # Light stars (real sparkle watermark)
                return s.score >= 0.35 and s.estimated_alpha >= 0.08

            lg_ok = _is_reliable_star(best_lg)
            sm_ok = _is_reliable_star(best_sm)

            detected_stars: List[DetectedStar] = []
            variant = "none"

            if lg_ok and sm_ok and best_lg is not None and best_sm is not None:
                dx   = best_sm.x - best_lg.x
                dy   = best_sm.y - best_lg.y
                dist = float(np.hypot(dx, dy))
                min_d = best_lg.size * 0.35
                max_d = best_lg.size * 2.0
                is_pair = (
                    min_d <= dist <= max_d
                    and dx >= -best_lg.size * 0.35
                    and dy >= -best_lg.size * 0.35
                )

                if is_pair:
                    detected_stars = [best_lg, best_sm]
                    variant = "dual_sparkle"
                else:
                    detected_stars = [best_lg]
                    variant = "single_large"
            elif lg_ok and best_lg is not None:
                detected_stars = [best_lg]
                variant = "single_large"
            elif sm_ok and best_sm is not None:
                detected_stars = [best_sm]
                variant = "single_small"

            if not detected_stars:
                continue

            # ── Bounding box ──────────────────────────────────────────────────
            pad   = max(4, int(detected_stars[0].size * 0.15))
            min_x = min(s.x - s.size // 2 for s in detected_stars) - pad
            min_y = min(s.y - s.size // 2 for s in detected_stars) - pad
            max_x = max(s.x + s.size // 2 for s in detected_stars) + pad
            max_y = max(s.y + s.size // 2 for s in detected_stars) + pad
            bbox  = (max(0, min_x), max(0, min_y), min(w, max_x), min(h, max_y))

            conf      = max(s.score for s in detected_stars)
            avg_alpha = float(np.mean([s.estimated_alpha for s in detected_stars]))
            polarity  = detected_stars[0].polarity
            det_scale = detected_stars[0].size / float(self._ref_size)

            # ── Masks ─────────────────────────────────────────────────────────
            binary_mask = self._build_binary_mask(h, w, detected_stars, grow=grow)
            # Composite per-pixel alpha maps from all detected stars
            alpha_map = np.zeros((h, w), dtype=np.float32)
            for s in detected_stars:
                alpha_map = np.maximum(
                    alpha_map,
                    self._build_scaled_alpha_map(h, w, s)
                )

            det_result = DetectionResult(
                detected=True,
                stars=detected_stars,
                bounding_box=bbox,
                confidence=conf,
                detected_scale=det_scale,
                variant=variant,
                corner=corner_name,
                polarity=polarity,
                avg_alpha=avg_alpha,
                mask=binary_mask,
                alpha_mask=alpha_map,
            )

            if best_result is None or conf > best_result.confidence:
                best_result = det_result

        if best_result is not None:
            return best_result

        # ── Fallback: not detected ────────────────────────────────────────────
        # Return detected=False with a conservative scaled bounding box so
        # callers can still offer a manual correction box, but do NOT apply
        # the high-confidence restoration path.
        scale  = base_scale
        sz_fb  = int(round(self._ref_size * scale))
        pad    = int(round(35 * scale))
        px     = max(0, w - sz_fb - pad)
        py     = max(0, h - sz_fb - pad)
        fb_box = (px, py, min(w, px + sz_fb), min(h, py + sz_fb))

        fb_star = DetectedStar(
            x=px + sz_fb // 2,
            y=py + sz_fb // 2,
            size=sz_fb,
            score=0.0, kind="large", polarity="light",
            estimated_alpha=0.30,
        )
        fb_alpha = self._build_scaled_alpha_map(h, w, fb_star)
        fb_mask  = self._build_binary_mask(h, w, [fb_star], grow=grow)

        return DetectionResult(
            detected=False,
            stars=[],
            bounding_box=fb_box,
            confidence=0.0,
            detected_scale=scale,
            variant="none",
            corner="bottom-right",
            polarity="light",
            avg_alpha=0.30,
            mask=fb_mask,
            alpha_mask=fb_alpha,
        )
