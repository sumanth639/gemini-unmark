"""Video Watermark Detection, Tracking, and Inpainting Engine with Audio Preservation.

Changes vs previous version:
- Uses the same WatermarkDetector + HybridRestorer pipeline as still images.
- Reverse-alpha uses the verified per-pixel alpha_mask (not a synthetic polygon).
- Temporal smoothing is restricted to the tight watermark bounding box only
  (not the entire 512x512 LaMa crop), preventing ghosting on clean background.
- FFmpeg remux uses check=True; failures are propagated as exceptions.
- ffmpeg return code is validated before returning the output path.
"""
from __future__ import annotations

import os
import shutil
import subprocess
import time
from pathlib import Path
from typing import Callable, Dict, Any, Optional, Tuple
import cv2
import numpy as np

from .detector import WatermarkDetector, DetectionResult
from .restorer import HybridRestorer


class VideoWatermarkProcessor:
    """End-to-end video watermark detection, tracking, and inpainting engine."""

    def __init__(self, restorer: Optional[HybridRestorer] = None):
        self.restorer  = restorer if restorer is not None else HybridRestorer()
        self.detector  = self.restorer.detector
        self.ffmpeg_path = shutil.which("ffmpeg") or "ffmpeg"

    # ------------------------------------------------------------------
    def get_video_info(self, video_path: str | Path) -> Dict[str, Any]:
        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            raise ValueError(f"Could not open video: {video_path}")
        w  = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h  = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = float(cap.get(cv2.CAP_PROP_FPS)) or 24.0
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        cap.release()
        return {"width": w, "height": h, "fps": fps,
                "total_frames": total,
                "duration": round(total / fps if fps > 0 else 0.0, 2)}

    # ------------------------------------------------------------------
    def detect_video_watermark(
        self,
        video_path: str | Path,
        max_scan_frames: int = 45,
    ) -> DetectionResult:
        """Scan initial keyframes to detect and validate watermark position."""
        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            raise ValueError(f"Could not open video: {video_path}")

        best: Optional[DetectionResult] = None
        idx = 0
        while cap.isOpened() and idx < max_scan_frames:
            ret, frame = cap.read()
            if not ret or frame is None:
                break
            if idx % 5 == 0:
                det = self.detector.detect(frame)
                if det.detected and (best is None or det.confidence > best.confidence):
                    best = det
                    if det.confidence >= 0.50:
                        break
            idx += 1
        cap.release()

        if best is not None:
            return best

        # Low-threshold fallback scan
        cap = cv2.VideoCapture(str(video_path))
        ret, frame = cap.read()
        cap.release()
        if ret and frame is not None:
            return self.detector.detect(frame, threshold=0.10)

        return DetectionResult(detected=False, stars=[],
                               bounding_box=(0, 0, 50, 50), confidence=0.0)

    # ------------------------------------------------------------------
    def _prepare_fast_alpha_patch(
        self,
        height: int,
        width: int,
        detection: DetectionResult,
    ) -> Optional[Tuple]:
        """
        Pre-compute reverse-alpha coefficients for per-frame application.
        Uses the verified alpha_mask from the detector, not a synthetic polygon.
        Returns (slice_y, slice_x, a3d, denom, W_color) or None.
        """
        if detection.alpha_mask is None or not np.any(detection.alpha_mask > 0.005):
            return None

        bx0, by0, bx1, by1 = detection.bounding_box
        pad = 4
        px0 = max(0, bx0 - pad); py0 = max(0, by0 - pad)
        px1 = min(width, bx1 + pad); py1 = min(height, by1 + pad)
        if px1 - px0 <= 0 or py1 - py0 <= 0:
            return None

        # Crop the alpha map to the bounding-box region
        a_patch = detection.alpha_mask[py0:py1, px0:px1].astype(np.float32)
        if not np.any(a_patch > 0.005):
            return None

        from .restorer import ALPHA_STABLE_MAX
        a3d   = np.clip(a_patch[..., None], 0.0, ALPHA_STABLE_MAX)
        denom = np.maximum(1.0 - ALPHA_STABLE_MAX, 1.0 - a3d)

        W_color = (
            np.array([255.0, 255.0, 255.0], np.float32)
            if detection.polarity == "light"
            else np.array([0.0, 0.0, 0.0], np.float32)
        )

        return (slice(py0, py1), slice(px0, px1), a3d, denom, W_color)

    # ------------------------------------------------------------------
    def process_video(
        self,
        input_path:  str | Path,
        output_path: str | Path,
        mode:  str = "hybrid",
        grow:  int = 3,
        tone:  int = 0,
        progress_callback: Optional[Callable[[int, int, float], None]] = None,
    ) -> Dict[str, Any]:
        """Inpaint watermark across all video frames, preserving audio."""
        input_path  = Path(input_path)
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        info  = self.get_video_info(input_path)
        w, h  = info["width"], info["height"]
        fps   = info["fps"]
        total = max(1, info["total_frames"])

        # 1. Detect once from keyframes
        detection = self.detect_video_watermark(input_path)

        cap = cv2.VideoCapture(str(input_path))
        if not cap.isOpened():
            raise ValueError(f"Could not open video: {input_path}")

        temp_video = output_path.with_name(f"_tmp_{output_path.name}")

        ffmpeg_cmd = [
            self.ffmpeg_path, "-y",
            "-f", "rawvideo", "-vcodec", "rawvideo",
            "-s", f"{w}x{h}", "-pix_fmt", "bgr24",
            "-r", str(fps), "-i", "-",
            "-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2",
            "-c:v", "libx264", "-pix_fmt", "yuv420p",
            "-preset", "faster", "-crf", "18",
            str(temp_video),
        ]
        proc = subprocess.Popen(
            ffmpeg_cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )

        fast_patch = self._prepare_fast_alpha_patch(h, w, detection)

        # Temporal smoothing buffer — only over the tight watermark bounding box
        bx0, by0, bx1, by1 = detection.bounding_box
        prev_wm_patch: Optional[np.ndarray] = None

        frame_count = 0
        start_time  = time.perf_counter()

        try:
            while cap.isOpened():
                ret, frame = cap.read()
                if not ret or frame is None:
                    break

                if fast_patch is not None and mode in ("reverse_alpha", "hybrid"):
                    # Apply pre-computed reverse-alpha on the bounding-box slice
                    s_y, s_x, a3d, denom, W_color = fast_patch
                    patch   = frame[s_y, s_x].astype(np.float32)
                    unmixed = np.clip((patch - a3d * W_color) / denom, 0, 255)
                    frame[s_y, s_x] = unmixed.astype(np.uint8)

                    if mode == "hybrid" and detection.mask is not None:
                        # Apply LaMa on binary mask region every Nth frame to handle
                        # opaque core (approximated; full per-frame LaMa is too slow)
                        if frame_count % 30 == 0:
                            frame, _ = self.restorer.restore(
                                frame, detection=detection,
                                grow=grow, tone=tone, mode="lama",
                                auto_detect=False,
                            )

                    cleaned_frame = frame
                else:
                    cleaned_frame, _ = self.restorer.restore(
                        frame, detection=detection,
                        grow=grow, tone=tone, mode=mode,
                        auto_detect=False,
                    )

                # ── Temporal smoothing — ONLY on the tight watermark bbox ──────
                wm_now = cleaned_frame[by0:by1, bx0:bx1].astype(np.float32)
                if prev_wm_patch is not None and wm_now.shape == prev_wm_patch.shape:
                    smoothed = 0.80 * wm_now + 0.20 * prev_wm_patch
                    cleaned_frame[by0:by1, bx0:bx1] = np.clip(smoothed, 0, 255).astype(np.uint8)
                prev_wm_patch = wm_now

                assert proc.stdin is not None
                proc.stdin.write(cleaned_frame.tobytes())
                frame_count += 1

                if progress_callback and frame_count % 10 == 0:
                    pct = round(frame_count / total * 100, 1)
                    progress_callback(frame_count, total, pct)

        finally:
            cap.release()
            if proc.stdin:
                proc.stdin.close()
            proc.wait()

        if proc.returncode != 0:
            temp_video.unlink(missing_ok=True)
            raise RuntimeError(f"FFmpeg encoding failed (code {proc.returncode})")

        # 2. Remux audio (check=True so failures raise)
        remux_cmd = [
            self.ffmpeg_path, "-y",
            "-i", str(temp_video),
            "-i", str(input_path),
            "-c:v", "copy", "-c:a", "copy",
            "-map", "0:v:0",
            "-map", "1:a:0?",
            "-movflags", "+faststart",
            str(output_path),
        ]
        result = subprocess.run(
            remux_cmd,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            check=False,
        )
        temp_video.unlink(missing_ok=True)

        if result.returncode != 0:
            raise RuntimeError(
                f"FFmpeg audio remux failed (code {result.returncode}): "
                + result.stderr.decode(errors="replace")[:200]
            )

        if not output_path.exists() or output_path.stat().st_size == 0:
            raise RuntimeError("Output video file is empty or missing after remux.")

        elapsed = round(time.perf_counter() - start_time, 2)
        return {
            "success":          True,
            "output_path":      str(output_path),
            "frames_processed": frame_count,
            "elapsed_seconds":  elapsed,
            "processing_fps":   round(frame_count / elapsed, 1) if elapsed > 0 else 0.0,
            "detection":        detection.to_dict(),
        }
