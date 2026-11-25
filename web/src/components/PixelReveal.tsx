import React, { useEffect, useRef, useCallback } from "react";

interface PixelRevealProps {
  /** URL of the image to draw on the canvas */
  src: string;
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
  fit?: "cover" | "contain";
}

function clamp(v: number, min: number, max: number) {
  return Math.max(min, Math.min(max, v));
}

function easeInOutCubic(t: number) {
  return t < 0.5 ? 4 * t * t * t : 1 - Math.pow(-2 * t + 2, 3) / 2;
}

function drawPixelatedWithDynamics(
  canvas: HTMLCanvasElement,
  img: HTMLImageElement,
  pixelSizeX: number,
  pixelSizeY: number,
  offsetX: number,
  offsetY: number,
  fit: "cover" | "contain",
  shimmer: number = 0
) {
  const ctx = canvas.getContext("2d");
  if (!ctx || !img.naturalWidth || !img.naturalHeight) return;

  const cw = canvas.width;
  const ch = canvas.height;
  const sx = Math.max(1, Math.round(pixelSizeX));
  const sy = Math.max(1, Math.round(pixelSizeY));
  const tw = Math.max(1, Math.round(cw / sx));
  const th = Math.max(1, Math.round(ch / sy));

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
    let cropX = 0,
      cropY = 0,
      cropW = iw,
      cropH = ih;
    if (iRatio > cRatio) {
      cropW = ih * cRatio;
      cropX = (iw - cropW) / 2;
    } else {
      cropH = iw / cRatio;
      cropY = (ih - cropH) / 2;
    }
    bctx.drawImage(img, cropX + offsetX, cropY + offsetY, cropW, cropH, 0, 0, tw, th);
  } else {
    const iRatio = iw / ih;
    const cRatio = cw / ch;
    let dx = 0,
      dy = 0,
      dw = tw,
      dh = th;
    if (iRatio > cRatio) {
      dh = tw / iRatio;
      dy = (th - dh) / 2;
    } else {
      dw = th * iRatio;
      dx = (tw - dw) / 2;
    }
    bctx.drawImage(img, dx + offsetX, dy + offsetY, dw, dh);
  }

  // Draw scaled-up pixelated buffer to visible canvas
  ctx.imageSmoothingEnabled = false;
  ctx.clearRect(0, 0, cw, ch);
  ctx.drawImage(buf, 0, 0, tw, th, 0, 0, cw, ch);

  // Subtle digital shimmer accent while heavily pixelated
  if (shimmer > 0.05) {
    ctx.fillStyle = `rgba(56, 189, 248, ${shimmer * 0.04})`;
    ctx.fillRect(0, 0, cw, ch);
  }
}

export default function PixelReveal({
  src,
  fromPixelSize = 1,
  toPixelSize = 42,
  durationMs = 800,
  direction = "out",
  onComplete,
  className = "",
  style = {},
  fit = "contain",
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

      const startTime = performance.now();

      const tick = (now: number) => {
        const elapsed = now - startTime;

        if (direction === "in") {
          // Phase 1: Smooth ease from clear (1) to pixelated (toPixelSize)
          // Phase 2: Once pixelated, stay active! Float, breathe, shift pixels dynamically like quantum data processing
          const transitionProgress = clamp(elapsed / durationMs, 0, 1);
          const eased = easeInOutCubic(transitionProgress);

          let baseSize = fromPixelSize + (toPixelSize - fromPixelSize) * eased;

          // Continuous organic dynamic motion while backend is processing
          if (transitionProgress >= 1) {
            const loopTime = (elapsed - durationMs) * 0.003; // Time in seconds
            // Breathing oscillation between (toPixelSize - 8) and (toPixelSize + 10)
            const pulse = Math.sin(loopTime * 3.5) * 6;
            // Independent X and Y micro jitter creates living pixel grid morph
            const jitterX = Math.sin(loopTime * 7.2) * 3;
            const jitterY = Math.cos(loopTime * 5.8) * 3;

            // Micro floating offset in texture sampling
            const microOffsetX = Math.sin(loopTime * 4.0) * 1.5;
            const microOffsetY = Math.cos(loopTime * 4.0) * 1.5;

            const sizeX = Math.max(12, baseSize + pulse + jitterX);
            const sizeY = Math.max(12, baseSize + pulse + jitterY);
            const shimmer = 0.5 + 0.5 * Math.sin(loopTime * 5.0);

            drawPixelatedWithDynamics(canvas, img, sizeX, sizeY, microOffsetX, microOffsetY, fit, shimmer);
          } else {
            drawPixelatedWithDynamics(canvas, img, baseSize, baseSize, 0, 0, fit, 0);
          }

          // In "in" mode, keep looping continuously until parent switches to "revealing" ("out")
          rafRef.current = requestAnimationFrame(tick);
        } else {
          // "out" mode: Smoothly depixelate down to 1 with an elegant settling ease
          const progress = clamp(elapsed / durationMs, 0, 1);
          const eased = easeInOutCubic(progress);

          // Eases down from toPixelSize (e.g. 42) down to 1
          const currentSize = toPixelSize - (toPixelSize - 1) * eased;
          const shimmer = Math.max(0, (1 - progress) * 0.6);

          drawPixelatedWithDynamics(canvas, img, currentSize, currentSize, 0, 0, fit, shimmer);

          if (progress < 1) {
            rafRef.current = requestAnimationFrame(tick);
          } else {
            // Draw clean 1:1 final sharp frame
            drawPixelatedWithDynamics(canvas, img, 1, 1, 0, 0, fit, 0);
            onComplete?.();
          }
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
