/**
 * Hybrid Watermark Inpainter:
 * 1. Prioritizes local high-fidelity LaMa ONNX Neural Inpainter (via local API on port 8000)
 *    using unified detect→restore pipeline (single detection pass, no hardcoded coordinates).
 * 2. Provides advanced inward-marching boundary diffusion as an in-browser fallback.
 */

export interface WatermarkConfig {
  x: number;
  y: number;
  width: number;
  height: number;
  grow: number;
  strength?: number;
  tone?: number; // Tone adjustment: -50 (darken) to +50 (lighten), 0 = neutral
}

// Reference dimensions from the verified 48×48 sparkle extracted from a 1408×768 image.
// Used only for display in the settings panel; actual coordinates come from /api/detect.
export const DEFAULT_PRESET = {
  refWidth:  1408,
  refHeight: 768,
  refSparkleSize: 48,
  x:      1264,
  y:      624,
  width:  48,
  height: 48,
  grow:   3,
  strength: 5,
  tone:   0,
};

export interface InpaintResult {
  blob: Blob;
  previewUrl: string;
  originalUrl: string;
  width: number;
  height: number;
  durationMs: number;
  engine: "LaMa Neural AI" | "In-Browser Client";
}

/**
 * Estimate watermark bounding box from image dimensions using a resolution-
 * independent scale formula derived from the verified 48×48 reference at 1408×768.
 *
 * Actual coordinates come from the backend /api/detect response whenever
 * the server is available; this is used only as a visual hint before detection.
 */
export function getScaledWatermark(imgWidth: number, imgHeight: number): WatermarkConfig {
  // Reference: 1408×768 image, sparkle at x:1264-1311, y:624-671 (48×48 px)
  // Primary star box spans ~114px wide at 768-short-side resolution.
  const refShort = 768;
  const scale    = Math.max(0.4, Math.min(imgWidth, imgHeight) / refShort);

  // Offset from bottom-right corner (derived from reference image measurements)
  const marginRight  = Math.round(96 * scale);
  const marginBottom = Math.round(96 * scale);
  const boxW         = Math.round(114 * scale);
  const boxH         = Math.round(114 * scale);

  const x0 = Math.max(0, imgWidth  - marginRight  - boxW);
  const y0 = Math.max(0, imgHeight - marginBottom - boxH);

  return {
    x:        x0,
    y:        y0,
    width:    Math.min(boxW,  imgWidth  - x0),
    height:   Math.min(boxH,  imgHeight - y0),
    grow:     Math.max(3, Math.round(3 * scale)),
    strength: DEFAULT_PRESET.strength,
    tone:     0,
  };
}

/**
 * Get configured LaMa API URL (defaults to local http://127.0.0.1:8000)
 */
export function getApiBaseUrl(): string {
  if (typeof window !== "undefined") {
    const saved = localStorage.getItem("gemini_unmark_api_url");
    if (saved) return saved.trim().replace(/\/+$/, "");
    // If the web UI is being served directly from Python FastAPI server (http://localhost:8000)
    if (window.location.port === "8000") {
      return window.location.origin;
    }
  }
  return "http://127.0.0.1:8000";
}

export function setApiBaseUrl(url: string): void {
  if (typeof window !== "undefined") {
    if (!url || url.trim() === "" || url.trim() === "http://127.0.0.1:8000") {
      localStorage.removeItem("gemini_unmark_api_url");
    } else {
      localStorage.setItem("gemini_unmark_api_url", url.trim().replace(/\/+$/, ""));
    }
  }
}

/**
 * Check if the high-fidelity LaMa neural inpainter server is running.
 */
export async function checkLocalLamaServer(customUrl?: string): Promise<{
  available: boolean;
  engine?: string;
  model?: string;
  url: string;
}> {
  const base = customUrl || getApiBaseUrl();
  try {
    const res = await fetch(`${base}/api/health`, {
      signal: AbortSignal.timeout(2000),
    });
    if (res.ok) {
      const data = await res.json();
      return {
        available: true,
        engine: data.engine || "LaMa AI Neural Inpainter (ONNX)",
        model: data.model || "lama.onnx",
        url: base,
      };
    }
  } catch {
    // server not running
  }
  return { available: false, url: base };
}

export interface DetectionApiResponse {
  detected: boolean;
  variant?: "dual_sparkle" | "single_large" | "single_small" | "none" | "custom";
  corner?: "bottom-right" | "bottom-left" | "top-right" | "top-left" | "custom";
  polarity?: "light" | "dark";
  confidence: number;
  avg_alpha?: number;
  stars: Array<{
    x: number;
    y: number;
    size: number;
    score: number;
    kind: string;
    polarity?: string;
    estimated_alpha?: number;
  }>;
  bounding_box: { x: number; y: number; width: number; height: number };
}

/**
 * Automatically locate Gemini sparkle watermark(s) anywhere in the image using multi-scale template matching.
 */
export async function detectWatermarkApi(
  file: File,
  customUrl?: string
): Promise<DetectionApiResponse | null> {
  const base = customUrl || getApiBaseUrl();
  try {
    const formData = new FormData();
    formData.append("file", file);
    const res = await fetch(`${base}/api/detect`, {
      method: "POST",
      body: formData,
      signal: AbortSignal.timeout(3000),
    });
    if (res.ok) {
      return (await res.json()) as DetectionApiResponse;
    }
  } catch {
    // Server offline or detection timeout
  }
  return null;
}

/**
 * Helper to get natural dimensions of an image File.
 */
export function getImageNaturalDimensions(file: File): Promise<{ width: number; height: number }> {
  return new Promise((resolve) => {
    const url = URL.createObjectURL(file);
    const img = new Image();
    img.onload = () => {
      const w = img.naturalWidth || img.width;
      const h = img.naturalHeight || img.height;
      URL.revokeObjectURL(url);
      resolve({ width: w, height: h });
    };
    img.onerror = () => {
      URL.revokeObjectURL(url);
      resolve({ width: 1376, height: 768 });
    };
    img.src = url;
  });
}

/**
 * Creates a binary mask canvas with the precise 12-point concave sparkle star.
 */
export function createSparkleMask(
  canvasWidth: number,
  canvasHeight: number,
  box: WatermarkConfig
): HTMLCanvasElement {
  const maskCanvas = document.createElement("canvas");
  maskCanvas.width = canvasWidth;
  maskCanvas.height = canvasHeight;
  const ctx = maskCanvas.getContext("2d", { willReadFrequently: true });
  if (!ctx) return maskCanvas;

  ctx.fillStyle = "black";
  ctx.fillRect(0, 0, canvasWidth, canvasHeight);

  const { x, y, width: w, height: h, grow } = box;

  // 12 control points normalized to (0..1, 0..1)
  const basePts = [
    [0.50, 0.00],
    [0.56, 0.22],
    [0.72, 0.38],
    [1.00, 0.50],
    [0.72, 0.62],
    [0.56, 0.78],
    [0.50, 1.00],
    [0.44, 0.78],
    [0.28, 0.62],
    [0.00, 0.50],
    [0.28, 0.38],
    [0.44, 0.22],
  ];

  const drawStar = (sx: number, sy: number, sw: number, sh: number) => {
    ctx.beginPath();
    for (let i = 0; i < basePts.length; i++) {
      const px = sx + basePts[i][0] * sw;
      const py = sy + basePts[i][1] * sh;
      if (i === 0) ctx.moveTo(px, py);
      else ctx.lineTo(px, py);
    }
    ctx.closePath();
    ctx.fillStyle = "white";
    ctx.fill();

    if (grow > 0) {
      ctx.strokeStyle = "white";
      ctx.lineWidth = grow * 2;
      ctx.lineJoin = "round";
      ctx.stroke();
    }
  };

  if (w >= 50 && h >= 50) {
    // Dual-star constellation (Google Gemini sparkle logo)
    // Primary star (top-left)
    const pw = Math.round(w * 0.58);
    const ph = Math.round(h * 0.58);
    drawStar(x + Math.round(w * 0.04), y + Math.round(h * 0.04), pw, ph);

    // Secondary star (bottom-right)
    const sw = Math.round(w * 0.38);
    const sh = Math.round(h * 0.38);
    drawStar(x + Math.round(w * 0.58), y + Math.round(h * 0.58), sw, sh);
  } else {
    // Single star
    drawStar(x, y, w, h);
  }

  return maskCanvas;
}

/**
 * Fast inward-marching boundary diffusion inpainter that never leaks
 * the white watermark pixels into the output.
 */
export function inpaintCanvas(
  ctx: CanvasRenderingContext2D,
  width: number,
  height: number,
  maskCanvas: HTMLCanvasElement,
  box: WatermarkConfig
): void {
  const pad = Math.max(25, Math.round(box.width * 0.6));
  const x0 = Math.max(0, box.x - pad);
  const y0 = Math.max(0, box.y - pad);
  const x1 = Math.min(width, box.x + box.width + pad);
  const y1 = Math.min(height, box.y + box.height + pad);

  const subW = x1 - x0;
  const subH = y1 - y0;
  if (subW <= 0 || subH <= 0) return;

  const imgData = ctx.getImageData(x0, y0, subW, subH);
  const maskCtx = maskCanvas.getContext("2d", { willReadFrequently: true });
  if (!maskCtx) return;

  const maskData = maskCtx.getImageData(x0, y0, subW, subH);
  const img = imgData.data;
  const mask = maskData.data;

  const isMasked = new Uint8Array(subW * subH);
  let maskedCount = 0;
  for (let i = 0; i < isMasked.length; i++) {
    if (mask[i * 4] > 100) {
      isMasked[i] = 1;
      maskedCount++;
    }
  }

  if (maskedCount === 0) return;

  // Compute distance transform from unmasked boundary
  const dist = new Int16Array(subW * subH);
  dist.fill(-1);
  const queue: number[] = [];

  for (let y = 0; y < subH; y++) {
    for (let x = 0; x < subW; x++) {
      const idx = y * subW + x;
      if (!isMasked[idx]) {
        dist[idx] = 0;
      }
    }
  }

  // Find 1-ring boundary of masked pixels touching known pixels
  for (let y = 0; y < subH; y++) {
    for (let x = 0; x < subW; x++) {
      const idx = y * subW + x;
      if (isMasked[idx]) {
        let hasUnmasked = false;
        if (x > 0 && !isMasked[idx - 1]) hasUnmasked = true;
        else if (x < subW - 1 && !isMasked[idx + 1]) hasUnmasked = true;
        else if (y > 0 && !isMasked[idx - subW]) hasUnmasked = true;
        else if (y < subH - 1 && !isMasked[idx + subW]) hasUnmasked = true;

        if (hasUnmasked) {
          dist[idx] = 1;
          queue.push(idx);
        }
      }
    }
  }

  // Flood fill distance transform
  let head = 0;
  while (head < queue.length) {
    const cur = queue[head++];
    const cx = cur % subW;
    const cy = Math.floor(cur / subW);
    const curDist = dist[cur];

    const neighbors = [
      cy > 0 ? cur - subW : -1,
      cy < subH - 1 ? cur + subW : -1,
      cx > 0 ? cur - 1 : -1,
      cx < subW - 1 ? cur + 1 : -1,
    ];

    for (const n of neighbors) {
      if (n >= 0 && isMasked[n] && dist[n] === -1) {
        dist[n] = curDist + 1;
        queue.push(n);
      }
    }
  }

  // Buffers for RGB. Masked pixels are initialized to 0 to prevent white logo leakage.
  const rBuf = new Float32Array(subW * subH);
  const gBuf = new Float32Array(subW * subH);
  const bBuf = new Float32Array(subW * subH);

  for (let i = 0; i < subW * subH; i++) {
    if (!isMasked[i]) {
      rBuf[i] = img[i * 4];
      gBuf[i] = img[i * 4 + 1];
      bBuf[i] = img[i * 4 + 2];
    }
  }

  // Inpaint inward strictly by distance from outside border
  const maxDist = queue.length > 0 ? dist[queue[queue.length - 1]] : 1;
  const radius = 3;

  for (let d = 1; d <= maxDist; d++) {
    for (const idx of queue) {
      if (dist[idx] !== d) continue;
      const x = idx % subW;
      const y = Math.floor(idx / subW);

      let rAcc = 0;
      let gAcc = 0;
      let bAcc = 0;
      let totalWeight = 0;

      for (let dy = -radius; dy <= radius; dy++) {
        const ny = y + dy;
        if (ny < 0 || ny >= subH) continue;
        for (let dx = -radius; dx <= radius; dx++) {
          const nx = x + dx;
          if (nx < 0 || nx >= subW) continue;
          const nIdx = ny * subW + nx;

          if (dist[nIdx] < d && dist[nIdx] >= 0) {
            const distSq = dx * dx + dy * dy;
            if (distSq > radius * radius || distSq === 0) continue;

            const weight = 1.0 / (distSq * Math.sqrt(distSq));
            totalWeight += weight;
            rAcc += rBuf[nIdx] * weight;
            gAcc += gBuf[nIdx] * weight;
            bAcc += bBuf[nIdx] * weight;
          }
        }
      }

      if (totalWeight > 0) {
        rBuf[idx] = rAcc / totalWeight;
        gBuf[idx] = gAcc / totalWeight;
        bBuf[idx] = bAcc / totalWeight;
      }
    }
  }

  // Subtle smoothing pass across reconstructed area
  for (let pass = 0; pass < 2; pass++) {
    for (const idx of queue) {
      const x = idx % subW;
      const y = Math.floor(idx / subW);

      let rAcc = 0;
      let gAcc = 0;
      let bAcc = 0;
      let totalWeight = 0;

      for (let dy = -2; dy <= 2; dy++) {
        const ny = y + dy;
        if (ny < 0 || ny >= subH) continue;
        for (let dx = -2; dx <= 2; dx++) {
          const nx = x + dx;
          if (nx < 0 || nx >= subW) continue;
          const nIdx = ny * subW + nx;
          const distSq = dx * dx + dy * dy;
          if (distSq > 4 || distSq === 0) continue;

          const weight = 1.0 / (distSq + 0.5);
          totalWeight += weight;
          rAcc += rBuf[nIdx] * weight;
          gAcc += gBuf[nIdx] * weight;
          bAcc += bBuf[nIdx] * weight;
        }
      }

      if (totalWeight > 0) {
        rBuf[idx] = rAcc / totalWeight;
        gBuf[idx] = gAcc / totalWeight;
        bBuf[idx] = bAcc / totalWeight;
      }
    }
  }

  // Apply tone adjustment (lighten or darken masked patch)
  const tone = box.tone || 0;
  const toneFactor = tone !== 0 ? Math.max(0.2, Math.min(2.5, 1.0 + (tone / 100.0))) : 1.0;

  // Write back inpainted pixels smoothly
  for (let i = 0; i < isMasked.length; i++) {
    if (isMasked[i]) {
      const p = i * 4;
      img[p] = Math.max(0, Math.min(255, Math.round(rBuf[i] * toneFactor)));
      img[p + 1] = Math.max(0, Math.min(255, Math.round(gBuf[i] * toneFactor)));
      img[p + 2] = Math.max(0, Math.min(255, Math.round(bBuf[i] * toneFactor)));
    }
  }

  ctx.putImageData(imgData, x0, y0);
}

/**
 * Process a single image file with automatic LaMa Neural AI Server integration.
 */
export async function processImageFile(
  file: File,
  customBox?: WatermarkConfig,
  exportFormat: "keep" | "jpg" | "png" = "keep",
  quality = 0.95,
  preferredEngine: "auto" | "lama" | "client" = "auto",
  _isManualBox = false
): Promise<InpaintResult> {
  const startTime = performance.now();
  const originalUrl = URL.createObjectURL(file);

  const dims = await getImageNaturalDimensions(file);
  const box = customBox || getScaledWatermark(dims.width, dims.height);

  // Connect directly to local LaMa AI neural backend
  try {
    const formData = new FormData();
    formData.append("file", file);
    formData.append("x0", box.x.toString());
    formData.append("y0", box.y.toString());
    formData.append("x1", (box.x + box.width).toString());
    formData.append("y1", (box.y + box.height).toString());
    formData.append("grow", Math.max(4, box.grow).toString());
    formData.append("tone", (box.tone || 0).toString());
    formData.append("format", exportFormat);
    formData.append("quality", Math.round(quality * 100).toString());
    // Always restore the exact box coordinates selected on screen
    formData.append("auto_detect", "false");

    const res = await fetch(`${getApiBaseUrl()}/api/inpaint`, {
      method: "POST",
      body: formData,
      signal: AbortSignal.timeout(60000),
    });

    if (res.ok) {
      const blob = await res.blob();
      const previewUrl = URL.createObjectURL(blob);
      const durationMs = Math.round(performance.now() - startTime);

      return {
        blob,
        previewUrl,
        originalUrl,
        width: dims.width,
        height: dims.height,
        durationMs,
        engine: "LaMa Neural AI",
      };
    } else {
      const errText = await res.text();
      throw new Error(`LaMa Server error: ${errText || res.statusText}`);
    }
  } catch (err: any) {
    if (preferredEngine === "lama" || preferredEngine === "auto") {
      // If server is not reachable, provide a clear actionable message
      if (err.message && err.message.includes("Failed to fetch")) {
        throw new Error(
          "LaMa AI Server is not running. Please start the backend with: python server.py (or run: npm start)"
        );
      }
      throw err;
    }
  }

  // Fallback only if explicitly configured
  const canvas = document.createElement("canvas");
  canvas.width = dims.width;
  canvas.height = dims.height;
  const ctx = canvas.getContext("2d", { willReadFrequently: true });
  if (!ctx) throw new Error("Could not get 2D canvas context");

  const img = new Image();
  await new Promise<void>((resolve, reject) => {
    img.onload = () => resolve();
    img.onerror = reject;
    img.src = originalUrl;
  });

  ctx.drawImage(img, 0, 0);
  const maskCanvas = createSparkleMask(dims.width, dims.height, box);
  inpaintCanvas(ctx, dims.width, dims.height, maskCanvas, box);

  let mimeType = file.type;
  if (exportFormat === "jpg") mimeType = "image/jpeg";
  if (exportFormat === "png") mimeType = "image/png";
  if (!mimeType) mimeType = "image/jpeg";

  const blob = await new Promise<Blob>((resolve, reject) => {
    canvas.toBlob(
      (b) => {
        if (b) resolve(b);
        else reject(new Error("Canvas toBlob failed"));
      },
      mimeType,
      quality
    );
  });

  const previewUrl = URL.createObjectURL(blob);
  const durationMs = Math.round(performance.now() - startTime);

  return {
    blob,
    previewUrl,
    originalUrl,
    width: dims.width,
    height: dims.height,
    durationMs,
    engine: "In-Browser Client",
  };
}

/**
 * Process a video file through the local server with audio preservation and temporal smoothing.
 */
export async function processVideoFile(
  file: File,
  grow = 3,
  tone = 0,
  mode: "hybrid" | "lama" | "reverse_alpha" = "hybrid"
): Promise<{
  blob: Blob;
  previewUrl: string;
  durationMs: number;
  framesProcessed?: number;
  fps?: number;
}> {
  const startTime = performance.now();
  const formData = new FormData();
  formData.append("file", file);
  formData.append("mode", mode);
  formData.append("grow", grow.toString());
  formData.append("tone", tone.toString());

  const res = await fetch(`${getApiBaseUrl()}/api/video/inpaint`, {
    method: "POST",
    body: formData,
  });

  if (!res.ok) {
    const errText = await res.text();
    throw new Error(errText || "Video inpainting failed");
  }

  const framesProcessed = parseInt(res.headers.get("X-Frames-Processed") || "0", 10);
  const fps = parseFloat(res.headers.get("X-Processing-Fps") || "0.0");
  const blob = await res.blob();
  const previewUrl = URL.createObjectURL(blob);
  const durationMs = Math.round(performance.now() - startTime);

  return { blob, previewUrl, durationMs, framesProcessed, fps };
}
