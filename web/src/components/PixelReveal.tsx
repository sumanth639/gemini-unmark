import React, { useEffect, useRef, useCallback } from "react";

interface PixelRevealProps {
  /** URL of the image to draw on the canvas */
  src: string;
  /** Starting pixel block size (high = very pixelated) */
  fromPixelSize?: number;
  /** Final pixel block size (1 = sharp) */
  toPixelSize?: number;
  /** Duration of the animation in milliseconds */
  durationMs?: number;
  /** Direction: 'in' = clear→pixelated (processing), 'out' = pixelated→clear (reveal) */
  direction?: "in" | "out";
  /** Called when the animation completes */
  onComplete?: () => void;
  className?: string;
  style?: React.CSSProperties;
  fit?: "cover" | "contain";
}

function clamp(v: number, min: number, max: number) {
  return Math.max(min, Math.min(max, v));
}

function easeInOut(t: number) {
  return t < 0.5 ? 2 * t * t : -1 + (4 - 2 * t) * t;
}

function drawPixelated(
  canvas: HTMLCanvasElement,
  img: HTMLImageElement,
  pixelSize: number,
  fit: "cover" | "contain"
) {
  const ctx = canvas.getContext("2d");
  if (!ctx || !img.naturalWidth || !img.naturalHeight) return;

  const cw = canvas.width;
  const ch = canvas.height;
  const size = Math.max(1, Math.round(pixelSize));
  const tw = Math.max(1, Math.round(cw / size));
  const th = Math.max(1, Math.round(ch / size));

  const buf = document.createElement("canvas");
  buf.width = tw;
  buf.height = th;
  const bctx = buf.getContext("2d")!;
  bctx.imageSmoothingEnabled = true;

  const iw = img.naturalWidth;
  const ih = img.naturalHeight;

  if (fit === "cover") {
    const iRatio = iw / ih;
    const cRatio = cw / ch;
    let cropX = 0, cropY = 0, cropW = iw, cropH = ih;
    if (iRatio > cRatio) { cropW = ih * cRatio; cropX = (iw - cropW) / 2; }
    else { cropH = iw / cRatio; cropY = (ih - cropH) / 2; }
    bctx.drawImage(img, cropX, cropY, cropW, cropH, 0, 0, tw, th);
  } else {
    const iRatio = iw / ih;
    const cRatio = cw / ch;
    let dx = 0, dy = 0, dw = tw, dh = th;
    if (iRatio > cRatio) { dh = tw / iRatio; dy = (th - dh) / 2; }
    else { dw = th * iRatio; dx = (tw - dw) / 2; }
    bctx.drawImage(img, dx, dy, dw, dh);
  }

  ctx.imageSmoothingEnabled = false;
  ctx.clearRect(0, 0, cw, ch);
  ctx.drawImage(buf, 0, 0, tw, th, 0, 0, cw, ch);
}

export default function PixelReveal({
  src,
  fromPixelSize = 1,
  toPixelSize = 48,
  durationMs = 900,
  direction = "out",
  onComplete,
  className = "",
  style = {},
  fit = "cover",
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
      canvas.width = Math.round(rect.width * dpr);
      canvas.height = Math.round(rect.height * dpr);

      const start = performance.now();

      const tick = (now: number) => {
        const raw = clamp((now - start) / durationMs, 0, 1);
        const eased = easeInOut(raw);

        const pixelSize =
          direction === "in"
            ? fromPixelSize + (toPixelSize - fromPixelSize) * eased   // 1→48 (pixelate)
            : toPixelSize + (fromPixelSize - toPixelSize) * eased;     // 48→1 (depixelate)

        drawPixelated(canvas, img, pixelSize, fit);

        if (raw < 1) {
          rafRef.current = requestAnimationFrame(tick);
        } else {
          drawPixelated(canvas, img, direction === "in" ? toPixelSize : 1, fit);
          onComplete?.();
        }
      };

      rafRef.current = requestAnimationFrame(tick);
    },
    [direction, fromPixelSize, toPixelSize, durationMs, fit, onComplete]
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
