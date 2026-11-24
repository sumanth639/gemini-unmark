"""Video Watermark Detection, Tracking, and Inpainting Engine with Audio Preservation."""
from __future__ import annotations

import os
import shutil
import subprocess
import time
from pathlib import Path
from typing import Callable, Optional, Tuple, Dict, Any
import cv2
import numpy as np

from .detector import WatermarkDetector, DetectionResult, render_star_polygon
from .restorer import HybridRestorer


class VideoWatermarkProcessor:
    """End-to-end video watermark detection, tracking, and inpainting engine."""

    def __init__(self, restorer: Optional[HybridRestorer] = None):
        self.restorer = restorer if restorer is not None else HybridRestorer()
        self.detector = self.restorer.detector
        self.ffmpeg_path = shutil.which("ffmpeg") or "ffmpeg"

    def get_video_info(self, video_path: str | Path) -> Dict[str, Any]:
        """Extract video metadata: width, height, fps, total_frames, duration."""
        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            raise ValueError(f"Could not open video file: {video_path}")

        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = float(cap.get(cv2.CAP_PROP_FPS)) or 24.0
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        duration = total_frames / fps if fps > 0 else 0.0
        cap.release()

        return {
            "width": width,
            "height": height,
            "fps": fps,
            "total_frames": total_frames,
            "duration": round(duration, 2),
        }

    def detect_video_watermark(
        self,
        video_path: str | Path,
        max_scan_frames: int = 45,
    ) -> DetectionResult:
        """Scan initial keyframes of video to detect and validate watermark variant and position."""
        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            raise ValueError(f"Could not open video file: {video_path}")

        best_detection: Optional[DetectionResult] = None
        frame_idx = 0

        while cap.isOpened() and frame_idx < max_scan_frames:
            ret, frame = cap.read()
            if not ret or frame is None:
                break

            # Sample every 5 frames
            if frame_idx % 5 == 0:
                det = self.detector.detect(frame)
                if det.detected:
                    if best_detection is None or det.confidence > best_detection.confidence:
                        best_detection = det
                        if det.confidence >= 0.50:
                            break

            frame_idx += 1

        cap.release()

        if best_detection is not None:
            return best_detection

        # Fallback to corner anchor if not detected with high confidence
        cap = cv2.VideoCapture(str(video_path))
        ret, frame = cap.read()
        cap.release()
        if ret and frame is not None:
            return self.detector.detect(frame, threshold=0.10)

        return DetectionResult(
            detected=False,
            stars=[],
            bounding_box=(0, 0, 50, 50),
            confidence=0.0,
        )

    def prepare_fast_alpha_patch(
        self,
        height: int,
        width: int,
        detection: DetectionResult,
    ) -> Optional[Tuple[slice, slice, np.ndarray, np.ndarray, np.ndarray, np.ndarray]]:
        """Pre-compute mathematical reverse alpha matrices for 1000+ FPS video processing."""
        if not detection.stars:
            return None

        bx0, by0, bx1, by1 = detection.bounding_box
        pad = 8
        px0 = max(0, bx0 - pad)
        py0 = max(0, by0 - pad)
        px1 = min(width, bx1 + pad)
        py1 = min(height, by1 + pad)
        pw = px1 - px0
        ph = py1 - py0
        if pw <= 0 or ph <= 0:
            return None

        alpha_patch = np.zeros((ph, pw), dtype=np.float32)

        for star in detection.stars:
            sz = star.size
            r = sz // 2
            sx0 = max(0, star.x - r) - px0
            sy0 = max(0, star.y - r) - py0
            sx1 = min(width, star.x + r) - px0
            sy1 = min(height, star.y + r) - py0

            sw = sx1 - sx0
            sh = sy1 - sy0
            if sw <= 0 or sh <= 0:
                continue

            star_poly = render_star_polygon(sz).astype(np.float32) / 255.0
            star_poly = cv2.resize(star_poly, (sw, sh), interpolation=cv2.INTER_LINEAR)
            star_soft = cv2.GaussianBlur(star_poly, (3, 3), 0)

            target_alpha = max(0.15, min(0.65, star.estimated_alpha))
            star_alpha = star_soft * target_alpha

            alpha_patch[sy0:sy1, sx0:sx1] = np.maximum(
                alpha_patch[sy0:sy1, sx0:sx1], star_alpha
            )

        if not np.any(alpha_patch > 0.02):
            return None

        if detection.polarity == "light":
            W_color = np.array([255.0, 255.0, 255.0], dtype=np.float32)
        else:
            W_color = np.array([0.0, 0.0, 0.0], dtype=np.float32)

        a3d = np.clip(alpha_patch[..., None], 0.0, 0.70)
        denom_patch = np.maximum(0.20, 1.0 - a3d)
        weight_patch = np.clip(alpha_patch[..., None] / 0.15, 0.0, 1.0)

        slice_y = slice(py0, py1)
        slice_x = slice(px0, px1)

        return slice_y, slice_x, a3d, denom_patch, weight_patch, W_color

    def process_video(
        self,
        input_path: str | Path,
        output_path: str | Path,
        mode: str = "hybrid",
        grow: int = 3,
        tone: int = 0,
        progress_callback: Optional[Callable[[int, int, float], None]] = None,
    ) -> Dict[str, Any]:
        """Inpaint watermark across all video frames with temporal smoothing and audio preservation."""
        input_path = Path(input_path)
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        info = self.get_video_info(input_path)
        width, height = info["width"], info["height"]
        fps = info["fps"]
        total_frames = max(1, info["total_frames"])

        # 1. Detect watermark in video
        detection = self.detect_video_watermark(input_path)

        cap = cv2.VideoCapture(str(input_path))
        if not cap.isOpened():
            raise ValueError(f"Could not open video: {input_path}")

        # Temporary raw mp4 for video frames
        temp_video = output_path.with_name(f"temp_raw_{output_path.name}")

        # Setup FFmpeg output pipe with even-dimension padding filter for H.264 compatibility
        ffmpeg_cmd = [
            self.ffmpeg_path,
            "-y",
            "-f", "rawvideo",
            "-vcodec", "rawvideo",
            "-s", f"{width}x{height}",
            "-pix_fmt", "bgr24",
            "-r", str(fps),
            "-i", "-",  # Read from stdin
            "-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2",
            "-c:v", "libx264",
            "-pix_fmt", "yuv420p",
            "-preset", "faster",
            "-crf", "18",
            str(temp_video),
        ]

        proc = subprocess.Popen(
            ffmpeg_cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )

        frame_count = 0
        prev_patch = None
        crop_coords = None

        # Determine context crop bounds around watermark for fast temporal processing
        if detection.detected or detection.bounding_box:
            bx0, by0, bx1, by1 = detection.bounding_box
            cx = (bx0 + bx1) // 2
            cy = (by0 + by1) // 2
            crop_size = min(512, min(width, height))
            cx0 = max(0, min(width - crop_size, cx - crop_size // 2))
            cy0 = max(0, min(height - crop_size, cy - crop_size // 2))
            cx1 = cx0 + crop_size
            cy1 = cy0 + crop_size
            crop_coords = (cx0, cy0, cx1, cy1)

        # Precompute reverse alpha matrices for ultra-fast frame processing
        fast_patch = self.prepare_fast_alpha_patch(height, width, detection)

        start_time = time.perf_counter()

        try:
            while cap.isOpened():
                ret, frame = cap.read()
                if not ret or frame is None:
                    break

                # Apply fast reverse alpha blending if patch is precomputed
                if fast_patch is not None and mode in ("reverse_alpha", "hybrid"):
                    s_y, s_x, a3d, denom, weight, W_color = fast_patch
                    patch = frame[s_y, s_x].astype(np.float32)
                    unmixed = (patch - a3d * W_color) / denom
                    restored = np.clip(unmixed * weight + patch * (1.0 - weight), 0, 255).astype(np.uint8)
                    frame[s_y, s_x] = restored
                    cleaned_frame = frame
                else:
                    # Fallback to general hybrid restorer
                    cleaned_frame, _ = self.restorer.restore(
                        frame,
                        box=detection.bounding_box,
                        grow=grow,
                        tone=tone,
                        mode=mode,
                        auto_detect=False,
                    )

                # Temporal smoothing on repaired context patch to prevent flicker
                if crop_coords is not None and prev_patch is not None:
                    cx0, cy0, cx1, cy1 = crop_coords
                    cur_patch = cleaned_frame[cy0:cy1, cx0:cx1].astype(np.float32)
                    smoothed_patch = 0.85 * cur_patch + 0.15 * prev_patch
                    cleaned_frame[cy0:cy1, cx0:cx1] = np.clip(smoothed_patch, 0, 255).astype(np.uint8)
                    prev_patch = smoothed_patch
                elif crop_coords is not None:
                    cx0, cy0, cx1, cy1 = crop_coords
                    prev_patch = cleaned_frame[cy0:cy1, cx0:cx1].astype(np.float32)

                # Write raw BGR frame into ffmpeg pipe
                assert proc.stdin is not None
                proc.stdin.write(cleaned_frame.tobytes())
                frame_count += 1

                if progress_callback and frame_count % 10 == 0:
                    pct = round((frame_count / total_frames) * 100, 1)
                    progress_callback(frame_count, total_frames, pct)

        finally:
            cap.release()
            if proc.stdin:
                proc.stdin.close()
            proc.wait()

        # 2. Re-mux audio from original video into the repaired video without re-encoding audio
        remux_cmd = [
            self.ffmpeg_path,
            "-y",
            "-i", str(temp_video),
            "-i", str(input_path),
            "-c:v", "copy",
            "-c:a", "copy",
            "-map", "0:v:0",
            "-map", "1:a:0?",  # Optional audio stream from input
            "-movflags", "+faststart",
            str(output_path),
        ]
        subprocess.run(
            remux_cmd,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            check=False,
        )

        # Cleanup temp raw video
        if temp_video.exists():
            try:
                temp_video.unlink()
            except Exception:
                pass

        elapsed = round(time.perf_counter() - start_time, 2)
        fps_proc = round(frame_count / elapsed, 1) if elapsed > 0 else 0.0

        return {
            "success": True,
            "output_path": str(output_path),
            "frames_processed": frame_count,
            "elapsed_seconds": elapsed,
            "processing_fps": fps_proc,
            "detection": detection.to_dict(),
        }
