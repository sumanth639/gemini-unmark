#!/usr/bin/env python3
"""High-Performance LaMa AI Inpainting API Server for Gemini Unmark Web UI.

Unified detect → restore pipeline:
  POST /api/detect   → returns detection result (coordinates, confidence, scale)
  POST /api/inpaint  → runs detect then restore; reuses detection inside the
                       same request so watermark is not detected twice with
                       different logic.
"""
from __future__ import annotations

import argparse
import os
import time
from pathlib import Path

import cv2
import numpy as np
import uvicorn
from fastapi import FastAPI, UploadFile, File, Form, Response, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

import tempfile

from gemini_unmark.lama import LamaInpainter
from gemini_unmark.restorer import HybridRestorer
from gemini_unmark.video import VideoWatermarkProcessor

app = FastAPI(title="Gemini Unmark LaMa Server")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── Initialise engines once ────────────────────────────────────────────────────
print("Initialising LaMa ONNX Neural Inpainter & Hybrid Restorer…")
inpainter       = LamaInpainter()
_               = inpainter.session          # Preload ONNX session
restorer        = HybridRestorer(inpainter=inpainter)
video_processor = VideoWatermarkProcessor(restorer=restorer)
print("Engines ready.")


# ── Health ─────────────────────────────────────────────────────────────────────
@app.get("/api/health")
def health():
    return {
        "status":        "ok",
        "engine":        "LaMa Neural AI + Hybrid Reverse-Alpha (ONNX)",
        "model":         inpainter.model_path.name,
        "providers":     inpainter.session.get_providers(),
        "video_support": bool(video_processor.ffmpeg_path),
    }


# ── Detect ──────────────────────────────────────────────────────────────────────
@app.post("/api/detect")
async def detect_watermark_endpoint(file: UploadFile = File(...)):
    content = await file.read()
    nparr   = np.frombuffer(content, np.uint8)
    img_bgr = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
    if img_bgr is None:
        return Response(content=b"Invalid image format", status_code=400)

    det = restorer.detector.detect(img_bgr)
    return det.to_dict()


# ── Inpaint ─────────────────────────────────────────────────────────────────────
@app.post("/api/inpaint")
async def inpaint_image(
    file:   UploadFile = File(...),
    grow:   int  = Form(3),
    tone:   int  = Form(0),
    mode:   str  = Form("hybrid"),    # 'hybrid' | 'lama' | 'reverse_alpha'
    format: str  = Form("keep"),
    quality: int = Form(95),
    # Legacy coordinate params accepted but ignored when mode=hybrid/auto
    x0: int = Form(0),
    y0: int = Form(0),
    x1: int = Form(0),
    y1: int = Form(0),
    auto_detect: bool = Form(True),
):
    start  = time.perf_counter()
    content = await file.read()
    nparr   = np.frombuffer(content, np.uint8)
    img_bgr = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
    if img_bgr is None:
        return Response(content=b"Invalid image format", status_code=400)

    h, w = img_bgr.shape[:2]

    # ── Detection pass ─────────────────────────────────────────────────────────
    if auto_detect:
        detection = restorer.detector.detect(img_bgr, grow=grow)
    else:
        # Manual box supplied by frontend — build a proper DetectionResult with
        # scaled alpha mask and star inpaint mask at user's exact coordinates.
        from gemini_unmark.detector import DetectionResult, DetectedStar
        bx0 = max(0, x0); by0 = max(0, y0)
        bx1 = min(w, x1 if x1 > x0 else (bx0 + 48))
        by1 = min(h, y1 if y1 > y0 else (by0 + 48))
        bw = max(16, bx1 - bx0)
        bh = max(16, by1 - by0)
        cx = bx0 + bw // 2
        cy = by0 + bh // 2
        sz = max(bw, bh)

        star = DetectedStar(
            x=cx,
            y=cy,
            size=sz,
            score=1.0,
            kind="large",
            polarity="light",
            estimated_alpha=0.30,
        )
        manual_mask = restorer.detector._build_binary_mask(h, w, [star], grow=grow)
        manual_alpha = restorer.detector._build_scaled_alpha_map(h, w, star)

        detection = DetectionResult(
            detected=True,
            stars=[star],
            bounding_box=(bx0, by0, bx1, by1),
            confidence=1.0,
            detected_scale=sz / float(restorer.detector._ref_size),
            variant="custom",
            corner="custom",
            polarity="light",
            avg_alpha=0.30,
            mask=manual_mask,
            alpha_mask=manual_alpha,
        )

    cleaned_bgr, _ = restorer.restore(
        img_bgr,
        detection=detection,
        grow=grow,
        tone=tone,
        mode=mode,
        auto_detect=False,          # detection already done above
    )

    # ── Encode output ─────────────────────────────────────────────────────────
    ext        = ".jpg"
    media_type = "image/jpeg"
    params     = [cv2.IMWRITE_JPEG_QUALITY, quality]
    fname      = (file.filename or "").lower()
    if format == "png" or (format == "keep" and fname.endswith(".png")):
        ext        = ".png"
        media_type = "image/png"
        params     = [cv2.IMWRITE_PNG_COMPRESSION, 4]

    ok, encoded = cv2.imencode(ext, cleaned_bgr, params)
    if not ok:
        return Response(content=b"Encoding failed", status_code=500)

    elapsed = int((time.perf_counter() - start) * 1000)
    det_dict = detection.to_dict()
    return Response(
        content=encoded.tobytes(),
        media_type=media_type,
        headers={
            "X-Duration-Ms":      str(elapsed),
            "X-Engine":           "Hybrid-Reverse-Alpha+LaMa",
            "X-Confidence":       str(round(det_dict["confidence"], 4)),
            "X-Detected":         str(det_dict["detected"]),
            "X-Variant":          det_dict.get("variant", "none"),
        },
    )


# ── Video inpaint ───────────────────────────────────────────────────────────────
@app.post("/api/video/inpaint")
async def inpaint_video_endpoint(
    background_tasks: BackgroundTasks,
    file:  UploadFile = File(...),
    mode:  str = Form("hybrid"),
    grow:  int = Form(3),
    tone:  int = Form(0),
):
    suffix   = Path(file.filename or "video.mp4").suffix or ".mp4"
    temp_in  = tempfile.NamedTemporaryFile(delete=False, suffix=suffix)
    temp_out = tempfile.NamedTemporaryFile(delete=False, suffix=".mp4")
    temp_in.close(); temp_out.close()
    in_path  = Path(temp_in.name)
    out_path = Path(temp_out.name)

    try:
        with open(in_path, "wb") as f:
            while chunk := await file.read(1024 * 1024):
                f.write(chunk)

        result = video_processor.process_video(
            input_path=in_path, output_path=out_path,
            mode=mode, grow=grow, tone=tone,
        )

        def _cleanup():
            for p in (in_path, out_path):
                try:
                    p.unlink(missing_ok=True)
                except Exception:
                    pass

        background_tasks.add_task(_cleanup)

        return FileResponse(
            path=str(out_path),
            media_type="video/mp4",
            filename=f"watermark-removed-{file.filename or 'video.mp4'}",
            headers={
                "X-Frames-Processed": str(result.get("frames_processed", 0)),
                "X-Elapsed-Seconds":  str(result.get("elapsed_seconds", 0.0)),
                "X-Processing-Fps":   str(result.get("processing_fps", 0.0)),
            },
        )
    except Exception as e:
        for p in (in_path, out_path):
            try:
                p.unlink(missing_ok=True)
            except Exception:
                pass
        return Response(content=str(e).encode(), status_code=500)


# ── Static web UI ───────────────────────────────────────────────────────────────
dist_dir = Path(__file__).resolve().parent / "web" / "dist"
if dist_dir.exists():
    app.mount("/", StaticFiles(directory=str(dist_dir), html=True), name="static")


def main():
    default_port = int(os.environ.get("PORT", 8000))
    default_host = os.environ.get("HOST", "0.0.0.0") if "PORT" in os.environ else "127.0.0.1"

    parser = argparse.ArgumentParser(description="Gemini Unmark Server")
    parser.add_argument("--host", default=default_host)
    parser.add_argument("--port", type=int, default=default_port)
    args = parser.parse_args()

    print(f"\n{'='*55}")
    print(f" Gemini Unmark running at http://{args.host}:{args.port}")
    print(f"{'='*55}\n")
    uvicorn.run(app, host=args.host, port=args.port, log_level="info")


if __name__ == "__main__":
    main()
