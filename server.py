#!/usr/bin/env python3
"""High-Performance LaMa AI Inpainting API Server for Gemini Unmark Web UI."""
from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path
import cv2
import numpy as np
import uvicorn
from fastapi import FastAPI, UploadFile, File, Form, Response
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from gemini_unmark.lama import LamaInpainter, DEFAULT_BOX

app = FastAPI(title="Gemini Unmark LaMa Server")

# Enable CORS for Vite dev server (localhost:5173) and any origin
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Initialize LaMa inpainter once on startup
print("Initializing LaMa ONNX Neural Inpainter...")
inpainter = LamaInpainter()
# Preload session
_ = inpainter.session
print("LaMa Neural Engine is ready!")


@app.get("/api/health")
def health():
    return {
        "status": "ok",
        "engine": "LaMa AI Neural Inpainter (ONNX)",
        "model": str(inpainter.model_path.name),
        "providers": inpainter.session.get_providers(),
    }


@app.post("/api/detect")
async def detect_watermark_endpoint(file: UploadFile = File(...)):
    content = await file.read()
    nparr = np.frombuffer(content, np.uint8)
    img_bgr = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
    if img_bgr is None:
        return Response(content=b"Invalid image format", status_code=400)

    det = inpainter.detector.detect(img_bgr)
    return det.to_dict()


@app.post("/api/inpaint")
async def inpaint_image(
    file: UploadFile = File(...),
    x0: int = Form(DEFAULT_BOX[0]),
    y0: int = Form(DEFAULT_BOX[1]),
    x1: int = Form(DEFAULT_BOX[2]),
    y1: int = Form(DEFAULT_BOX[3]),
    grow: int = Form(3),
    tone: int = Form(0),
    auto_detect: bool = Form(True),
    format: str = Form("keep"),
    quality: int = Form(95),
):
    start_time = time.perf_counter()
    content = await file.read()
    nparr = np.frombuffer(content, np.uint8)
    img_bgr = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
    if img_bgr is None:
        return Response(content=b"Invalid image format", status_code=400)

    # Run LaMa neural inpainting with multi-scale template detection and shape masking
    cleaned_bgr = inpainter.inpaint(
        img_bgr,
        box=(x0, y0, x1, y1),
        grow=grow,
        tone=tone,
        auto_detect=auto_detect,
    )

    # Determine export format
    ext = ".jpg"
    media_type = "image/jpeg"
    encode_params = [cv2.IMWRITE_JPEG_QUALITY, quality]

    filename = (file.filename or "").lower()
    if format == "png" or (format == "keep" and filename.endswith(".png")):
        ext = ".png"
        media_type = "image/png"
        encode_params = [cv2.IMWRITE_PNG_COMPRESSION, 4]

    success, encoded = cv2.imencode(ext, cleaned_bgr, encode_params)
    if not success:
        return Response(content=b"Image encoding failed", status_code=500)

    elapsed_ms = int((time.perf_counter() - start_time) * 1000)
    return Response(
        content=encoded.tobytes(),
        media_type=media_type,
        headers={"X-Duration-Ms": str(elapsed_ms), "X-Engine": "LaMa-ONNX"},
    )


# Serve production build if present
dist_dir = Path(__file__).resolve().parent / "web" / "dist"
if dist_dir.exists():
    app.mount("/", StaticFiles(directory=str(dist_dir), html=True), name="static")


def main():
    default_port = int(os.environ.get("PORT", 8000))
    default_host = os.environ.get("HOST", "0.0.0.0") if "PORT" in os.environ else "127.0.0.1"

    parser = argparse.ArgumentParser(description="Gemini Unmark LaMa API Server")
    parser.add_argument("--host", default=default_host, help=f"Host to bind (default: {default_host})")
    parser.add_argument("--port", type=int, default=default_port, help=f"Port to bind (default: {default_port})")
    args = parser.parse_args()

    print(f"\n=======================================================")
    print(f" Gemini Unmark LaMa AI Server running at:")
    print(f" http://{args.host}:{args.port}")
    print(f" Web UI: http://localhost:5173 or http://{args.host}:{args.port}")
    print(f"=======================================================\n")

    uvicorn.run(app, host=args.host, port=args.port, log_level="info")


if __name__ == "__main__":
    main()
