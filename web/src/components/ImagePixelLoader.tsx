import React, { useEffect, useRef, useState } from "react";

export interface ImagePixelLoaderProps {
  image: string;
  alt?: string;
  width?: number | string;
  height?: number | string;
  fit?: "cover" | "contain" | "stretch";
  duration?: number;
  delay?: number;
  pixelSize?: number;
  easing?: "smooth" | "easeOut" | "linear";
  radius?: number | string;
  background?: string;
  borderColor?: string;
  borderWidth?: number;
  loop?: boolean;
  className?: string;
  style?: React.CSSProperties;
  onComplete?: () => void;
}

function clamp(value: number, min: number, max: number): number {
  return Math.max(min, Math.min(max, value));
}

function easeProgress(value: number, easing: "smooth" | "easeOut" | "linear"): number {
  const t = clamp(value, 0, 1);
  if (easing === "linear") return t;
  if (easing === "easeOut") return 1 - Math.pow(1 - t, 3);
  return t * t * (3 - 2 * t);
}

function imageRect(
  imageWidth: number,
  imageHeight: number,
  canvasWidth: number,
  canvasHeight: number,
  fit: "cover" | "contain" | "stretch"
) {
  if (fit === "stretch") {
    return { x: 0, y: 0, width: canvasWidth, height: canvasHeight };
  }
  const imageRatio = imageWidth / imageHeight;
  const canvasRatio = canvasWidth / canvasHeight;
  const shouldCover = fit === "cover";
  const useWidth = shouldCover ? imageRatio < canvasRatio : imageRatio > canvasRatio;

  if (useWidth) {
    const width = canvasWidth;
    const height = width / imageRatio;
    return { x: 0, y: (canvasHeight - height) / 2, width, height };
  }
  const height = canvasHeight;
  const width = height * imageRatio;
  return { x: (canvasWidth - width) / 2, y: 0, width, height };
}

function drawPixelatedImage(
  canvas: HTMLCanvasElement,
  source: HTMLImageElement,
  pixelSize: number,
  fit: "cover" | "contain" | "stretch"
) {
  const context = canvas.getContext("2d");
  if (!context || !source.naturalWidth || !source.naturalHeight) return;

  const width = Math.max(1, canvas.width);
  const height = Math.max(1, canvas.height);
  const cssWidth = Math.max(1, canvas.clientWidth || width);
  const cssHeight = Math.max(1, canvas.clientHeight || height);

  const blockSize = clamp(pixelSize, 1, Math.max(cssWidth, cssHeight));
  const tinyWidth = Math.max(1, Math.round(cssWidth / blockSize));
  const tinyHeight = Math.max(1, Math.round(cssHeight / blockSize));

  const buffer = document.createElement("canvas");
  const bufferContext = buffer.getContext("2d");
  if (!bufferContext) return;

  buffer.width = tinyWidth;
  buffer.height = tinyHeight;
  bufferContext.imageSmoothingEnabled = true;
  bufferContext.clearRect(0, 0, tinyWidth, tinyHeight);

  if (fit === "stretch") {
    bufferContext.drawImage(source, 0, 0, tinyWidth, tinyHeight);
  } else if (fit === "contain") {
    const rect = imageRect(source.naturalWidth, source.naturalHeight, tinyWidth, tinyHeight, fit);
    bufferContext.drawImage(source, rect.x, rect.y, rect.width, rect.height);
  } else {
    const sourceRatio = source.naturalWidth / source.naturalHeight;
    const targetRatio = cssWidth / cssHeight;
    let cropX = 0;
    let cropY = 0;
    let cropWidth = source.naturalWidth;
    let cropHeight = source.naturalHeight;

    if (sourceRatio > targetRatio) {
      cropWidth = source.naturalHeight * targetRatio;
      cropX = (source.naturalWidth - cropWidth) / 2;
    } else {
      cropHeight = source.naturalWidth / targetRatio;
      cropY = (source.naturalHeight - cropHeight) / 2;
    }
    bufferContext.drawImage(source, cropX, cropY, cropWidth, cropHeight, 0, 0, tinyWidth, tinyHeight);
  }

  context.clearRect(0, 0, width, height);
  context.imageSmoothingEnabled = false;
  context.drawImage(buffer, 0, 0, tinyWidth, tinyHeight, 0, 0, width, height);
}

export default function ImagePixelLoader({
  image,
  alt = "Pixel loaded image",
  fit = "cover",
  duration = 1.8,
  delay = 0.1,
  pixelSize = 32,
  easing = "smooth",
  radius = 16,
  background = "#09090b",
  borderColor = "rgba(255,255,255,0.1)",
  borderWidth = 1,
  loop = true,
  className = "",
  style = {},
  onComplete,
}: ImagePixelLoaderProps) {
  const frameRef = useRef<HTMLDivElement>(null);
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const imageRef = useRef<HTMLImageElement>(null);
  const animationRef = useRef<number | null>(null);

  const [frameSize, setFrameSize] = useState({ width: 320, height: 240 });
  const [imageReady, setImageReady] = useState(false);
  const [sharpOpacity, setSharpOpacity] = useState(0);

  useEffect(() => {
    if (!frameRef.current || typeof ResizeObserver === "undefined") return;
    const observer = new ResizeObserver(([entry]) => {
      const { width: measuredWidth, height: measuredHeight } = entry.contentRect;
      if (measuredWidth > 0 && measuredHeight > 0) {
        setFrameSize({ width: measuredWidth, height: measuredHeight });
      }
    });
    observer.observe(frameRef.current);
    return () => observer.disconnect();
  }, []);

  useEffect(() => {
    setImageReady(false);
    setSharpOpacity(0);
    const img = imageRef.current;
    if (img?.complete && img.naturalWidth > 0) {
      setImageReady(true);
    }
  }, [image]);

  useEffect(() => {
    const canvas = canvasRef.current;
    const imageElement = imageRef.current;
    if (!canvas || !imageElement) return;

    const pixelRatio = typeof window === "undefined" ? 1 : window.devicePixelRatio || 1;
    const canvasWidth = Math.max(1, Math.round(frameSize.width * pixelRatio));
    const canvasHeight = Math.max(1, Math.round(frameSize.height * pixelRatio));
    canvas.width = canvasWidth;
    canvas.height = canvasHeight;
    canvas.style.width = "100%";
    canvas.style.height = "100%";

    if (!imageReady) return;

    if (animationRef.current !== null) {
      cancelAnimationFrame(animationRef.current);
    }

    let startTime: number | null = null;
    const durationMs = Math.max(0.1, duration) * 1000;
    const delayMs = Math.max(0, delay) * 1000;
    const from = clamp(pixelSize, 2, 140);
    const smoothAmount = 0.7;
    const to = clamp(3 - smoothAmount * 2, 1, from);
    const fadeStart = clamp(0.78 - smoothAmount * 0.5, 0.16, 0.9);
    const maxSharpBlur = (1 - smoothAmount) * 10;

    setSharpOpacity(0);
    if (imageRef.current) {
      imageRef.current.style.opacity = "0";
      imageRef.current.style.filter = `blur(${maxSharpBlur}px)`;
    }

    drawPixelatedImage(canvas, imageElement, from, fit);

    const tick = (time: number) => {
      if (startTime === null) startTime = time;
      const elapsed = time - startTime;

      if (elapsed < delayMs) {
        animationRef.current = requestAnimationFrame(tick);
        return;
      }

      const raw = clamp((elapsed - delayMs) / durationMs, 0, 1);
      const eased = easeProgress(raw, easing);
      const animatedPixelSize = from + (to - from) * eased;

      drawPixelatedImage(canvas, imageElement, animatedPixelSize, fit);

      const opacity = clamp((raw - fadeStart) / (1 - fadeStart), 0, 1);
      if (imageRef.current) {
        imageRef.current.style.opacity = String(opacity);
        imageRef.current.style.filter = `blur(${maxSharpBlur * (1 - opacity)}px)`;
      }

      if (raw < 1) {
        animationRef.current = requestAnimationFrame(tick);
      } else {
        if (imageRef.current) {
          imageRef.current.style.opacity = "1";
          imageRef.current.style.filter = "blur(0px)";
        }
        if (onComplete) onComplete();
        if (loop) {
          // Pause briefly at 100% resolution before cycling back for processing effect
          setTimeout(() => {
            startTime = null;
            animationRef.current = requestAnimationFrame(tick);
          }, 600);
        }
      }
    };

    animationRef.current = requestAnimationFrame(tick);

    return () => {
      if (animationRef.current !== null) {
        cancelAnimationFrame(animationRef.current);
      }
    };
  }, [image, imageReady, frameSize.width, frameSize.height, fit, duration, delay, pixelSize, easing, loop, onComplete]);

  const sharpFit = fit === "stretch" ? "fill" : fit;

  return (
    <div
      ref={frameRef}
      className={`relative overflow-hidden select-none ${className}`}
      style={{
        borderRadius: radius,
        background,
        border: `${borderWidth}px solid ${borderColor}`,
        boxSizing: "border-box",
        ...style,
      }}
    >
      <canvas
        ref={canvasRef}
        aria-hidden={true}
        style={{ position: "absolute", inset: 0, display: "block", width: "100%", height: "100%" }}
      />
      <img
        ref={imageRef}
        src={image}
        alt={alt}
        draggable={false}
        onLoad={() => setImageReady(true)}
        style={{
          position: "absolute",
          inset: 0,
          width: "100%",
          height: "100%",
          display: "block",
          objectFit: sharpFit,
          opacity: sharpOpacity,
          filter: "blur(0px)",
          transition: "opacity 220ms ease, filter 220ms ease",
          userSelect: "none",
          pointerEvents: "none",
        }}
      />
    </div>
  );
}
