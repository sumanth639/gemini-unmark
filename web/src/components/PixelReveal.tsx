import React, { useEffect, useRef, useCallback } from "react";

export interface PixelCropRect {
  x: number;
  y: number;
  width: number;
  height: number;
}

interface PixelRevealProps {
  /** URL of the image to draw on the canvas */
  src: string;
  /** Optional crop coordinates in native image pixels (limits effect to logo area) */
  crop?: PixelCropRect;
  /** Starting pixel block size */
  fromPixelSize?: number;
  /** Peak pixel block size */
  toPixelSize?: number;
  /** Duration of transition in milliseconds */
  durationMs?: number;
  /** Direction: 'in' = pixelate and keep breathing/moving dynamically while waiting; 'out' = smoothly reveal to crystal clarity */
  direction?: "in" | "out";
  /** Called when the animation completes (direction='out') */
  onComplete?: () => void;
  className?: string;
  style?: React.CSSProperties;
}

function clamp(v: number, min: number, max: number) {
  return Math.max(min, Math.min(max, v));
}

function easeInOutCubic(t: number) {
  return t < 0.5 ? 4 * t * t * t : 1 - Math.pow(-2 * t + 2, 3) / 2;
}

function drawLocalPixelated(
  canvas: HTMLCanvasElement,
  img: HTMLImageElement,
  crop: PixelCropRect | undefined,
  pixelSizeX: number,
  pixelSizeY: number,
  shimmer: number = 0
) {
  const ctx = canvas.getContext("2d");
  if (!ctx || !img.naturalWidth || !img.naturalHeight) return;

  const cw = canvas.width;
  const ch = canvas.height;

  // Source box coordinates
  const sx = crop ? Math.max(0, crop.x) : 0;
  const sy = crop ? Math.max(0, crop.y) : 0;
  const sw = crop ? Math.min(img.naturalWidth - sx, crop.width) : img.naturalWidth;
  const sh = crop ? Math.min(img.naturalHeight - sy, crop.height) : img.naturalHeight;

  if (sw <= 0 || sh <= 0) return;

  const psX = Math.max(1, Math.round(pixelSizeX));
  const psY = Math.max(1, Math.round(pixelSizeY));
  const tw = Math.max(1, Math.round(cw / psX));
  const th = Math.max(1, Math.round(ch / psY));

  // Offscreen buffer for pixelation sampling
  const buf = document.createElement("canvas");
  buf.width = tw;
  buf.height = th;
  const bctx = buf.getContext("2d")!;
  bctx.imageSmoothingEnabled = true;

  // Draw source cropped area down into small buffer
  bctx.drawImage(img, sx, sy, sw, sh, 0, 0, tw, th);

  // Render back up with nearest-neighbor (pixelated)
  ctx.imageSmoothingEnabled = false;
  ctx.clearRect(0, 0, cw, ch);
  ctx.drawImage(buf, 0, 0, tw, th, 0, 0, cw, ch);

  // Soft digital glow accent on the logo area
  if (shimmer > 0.05) {
    ctx.fillStyle = `rgba(56, 189, 248, ${shimmer * 0.08})`;
    ctx.fillRect(0, 0, cw, ch);
  }
}

export default function PixelReveal({
  src,
  crop,
  fromPixelSize = 1,
  toPixelSize = 16,
  durationMs = 700,
  direction = "out",
  onComplete,
  className = "",
  style = {},
}: PixelRevealProps) {
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const rafRef = useRef<number | null>(null);
  const imgRef = useRef<HTMLImageElement | null>(null);

  const animate = useCallback(
    (img: HTMLImageElement) => {
      const canvas = canvasRef.current;
      if (!canvas) return;

      if (rafRef.current !== null) cancelAnimationFrame(rafRef.current);

      const dpr = window.devicePixelRatio || 1;
      const rect = canvas.getBoundingClientRect();
      canvas.width = Math.max(1, Math.round(rect.width * dpr));
      canvas.height = Math.max(1, Math.round(rect.height * dpr));

      const startTime = performance.now();

      const tick = (now: number) => {
        const elapsed = now - startTime;

        if (direction === "in") {
          // Pixelate into mosaic blocks in the logo box
          const progress = clamp(elapsed / durationMs, 0, 1);
          const eased = easeInOutCubic(progress);

          const baseSize = fromPixelSize + (toPixelSize - fromPixelSize) * eased;

          if (progress >= 1) {
            // While waiting for backend, subtly oscillate and drift pixel blocks
            const loopTime = (elapsed - durationMs) * 0.003;
            const pulse = Math.sin(loopTime * 4.0) * 2.5;
            const jitterX = Math.sin(loopTime * 6.5) * 1.5;
            const jitterY = Math.cos(loopTime * 5.5) * 1.5;

            const sizeX = Math.max(4, baseSize + pulse + jitterX);
            const sizeY = Math.max(4, baseSize + pulse + jitterY);
            const shimmer = 0.5 + 0.5 * Math.sin(loopTime * 4.0);

            drawLocalPixelated(canvas, img, crop, sizeX, sizeY, shimmer);
          } else {
            drawLocalPixelated(canvas, img, crop, baseSize, baseSize, 0);
          }

          rafRef.current = requestAnimationFrame(tick);
        } else {
          // Smooth reveal from pixelated back to sharp clean image
          const progress = clamp(elapsed / durationMs, 0, 1);
          const eased = easeInOutCubic(progress);

          const currentSize = toPixelSize - (toPixelSize - 1) * eased;
          const shimmer = Math.max(0, (1 - progress) * 0.5);

          drawLocalPixelated(canvas, img, crop, currentSize, currentSize, shimmer);

          if (progress < 1) {
            rafRef.current = requestAnimationFrame(tick);
          } else {
            drawLocalPixelated(canvas, img, crop, 1, 1, 0);
            onComplete?.();
          }
        }
      };

      rafRef.current = requestAnimationFrame(tick);
    },
    [direction, crop, fromPixelSize, toPixelSize, durationMs, onComplete]
  );

  useEffect(() => {
    const img = new Image();
    img.crossOrigin = "anonymous";
    imgRef.current = img;

    img.onload = () => animate(img);
    img.src = src;

    return () => {
      if (rafRef.current !== null) cancelAnimationFrame(rafRef.current);
      img.onload = null;
    };
  }, [src, animate]);

  return (
    <canvas
      ref={canvasRef}
      className={`block w-full h-full ${className}`}
      style={{ imageRendering: "pixelated", ...style }}
    />
  );
}
