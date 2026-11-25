import React, { useState, useRef, useCallback, useEffect } from "react";
import {
  Upload,
  Download,
  Settings,
  Sliders,
  CheckCircle2,
  Loader2,
  Maximize2,
  FileArchive,
  Code2,
  Crosshair,
  ArrowRightLeft,
  CopyCheck,
  X,
  ChevronUp,
  ChevronDown,
  Sparkles,
  Video,
} from "lucide-react";
import JSZip from "jszip";
import { saveAs } from "file-saver";
import {
  processImageFile,
  processVideoFile,
  type WatermarkConfig,
  type DetectionApiResponse,
  DEFAULT_PRESET,
  getScaledWatermark,
  checkLocalLamaServer,
  getApiBaseUrl,
  setApiBaseUrl,
  detectWatermarkApi,
} from "./utils/inpainter";

interface ProcessedItem {
  id: string;
  file: File;
  name: string;
  size: number;
  width: number;
  height: number;
  status: "pending" | "processing" | "done" | "error";
  isVideo?: boolean;
  originalUrl?: string;
  previewUrl?: string;
  blob?: Blob;
  durationMs?: number;
  engine?: string;
  error?: string;
  box: WatermarkConfig;
  detection?: DetectionApiResponse | null;
  isManualBox?: boolean;
  isDetecting?: boolean;
}

export default function App() {
  const [items, setItems] = useState<ProcessedItem[]>([]);
  const [selectedId, setSelectedId] = useState<string | null>(null);
  const [isProcessing, setIsProcessing] = useState(false);
  const [exportFormat, setExportFormat] = useState<"keep" | "jpg" | "png">("keep");
  const [quality, setQuality] = useState(0.95);
  const [showSettings, setShowSettings] = useState(false);
  const [splitPos, setSplitPos] = useState(50);
  const [zoomCorner, setZoomCorner] = useState(false);
  const [editorMode, setEditorMode] = useState<"preview" | "adjust">("preview");
  const [enableAdvancedControls, setEnableAdvancedControls] = useState(false);
  const [showTargetBox, setShowTargetBox] = useState(true);
  const [lamaServerAvailable, setLamaServerAvailable] = useState<boolean>(true);
  const [engineMode, setEngineMode] = useState<"auto" | "lama" | "client">("auto");
  const [customApiUrl, setCustomApiUrl] = useState<string>(() => getApiBaseUrl());
  const [isUploading, setIsUploading] = useState(false);
  const [uploadProgressText, setUploadProgressText] = useState("Opening image...");
  const [isDragging, setIsDragging] = useState(false);
  const dragCounter = useRef(0);

  const processingSteps = [
    "✨ Isolating Gemini alpha transparency...",
    "📐 Inverting optical watermark equations...",
    "🧠 Neural inpainting background texture...",
    "💎 Polishing pixel perfection...",
  ];
  const [procStepIdx, setProcStepIdx] = useState(0);

  const fileInputRef = useRef<HTMLInputElement>(null);
  const imageFrameRef = useRef<HTMLDivElement>(null);

  // Cycle fun processing text during cleaning
  useEffect(() => {
    if (!isProcessing && !items.some((it) => it.status === "processing")) return;
    const timer = setInterval(() => {
      setProcStepIdx((prev) => (prev + 1) % processingSteps.length);
    }, 1100);
    return () => clearInterval(timer);
  }, [isProcessing, items]);

  // Poll local LaMa AI server health
  useEffect(() => {
    let mounted = true;
    const checkServer = async () => {
      const res = await checkLocalLamaServer();
      if (mounted) {
        setLamaServerAvailable(res.available);
      }
    };
    checkServer();
    const timer = setInterval(checkServer, 4000);
    return () => {
      mounted = false;
      clearInterval(timer);
    };
  }, []);

  // Selected item
  const selectedItem = items.find((it) => it.id === selectedId) || items[0];

  // Navigate between images using up / down arrows
  const selectPrevImage = useCallback(() => {
    if (items.length <= 1) return;
    const currentIdx = items.findIndex((it) => it.id === (selectedId || items[0]?.id));
    const nextIdx = currentIdx <= 0 ? items.length - 1 : currentIdx - 1;
    setSelectedId(items[nextIdx].id);
  }, [items, selectedId]);

  const selectNextImage = useCallback(() => {
    if (items.length <= 1) return;
    const currentIdx = items.findIndex((it) => it.id === (selectedId || items[0]?.id));
    const nextIdx = currentIdx >= items.length - 1 ? 0 : currentIdx + 1;
    setSelectedId(items[nextIdx].id);
  }, [items, selectedId]);

  // Global Up / Down arrow keyboard navigation
  useEffect(() => {
    const handleKeyDown = (e: KeyboardEvent) => {
      if (
        e.target instanceof HTMLInputElement ||
        e.target instanceof HTMLTextAreaElement ||
        e.target instanceof HTMLSelectElement
      ) {
        return;
      }

      if (e.key === "ArrowUp" || e.key === "ArrowLeft") {
        e.preventDefault();
        selectPrevImage();
      } else if (e.key === "ArrowDown" || e.key === "ArrowRight") {
        e.preventDefault();
        selectNextImage();
      }
    };

    window.addEventListener("keydown", handleKeyDown);
    return () => window.removeEventListener("keydown", handleKeyDown);
  }, [selectPrevImage, selectNextImage]);

  // Helper to get image dimensions
  const getImageDimensions = (file: File): Promise<{ width: number; height: number }> => {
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
  };

  // Handle file addition: queue images & videos in pending state until user clicks start
  const handleFiles = useCallback(
    async (files: FileList | File[]) => {
      const validFiles = Array.from(files).filter((f) =>
        /\.(png|jpe?g|webp|bmp|mp4|mov|webm)$/i.test(f.name) ||
        f.type.startsWith("image/") ||
        f.type.startsWith("video/")
      );
      if (!validFiles.length) return;

      setIsUploading(true);
      setUploadProgressText(`Opening ${validFiles.length} file${validFiles.length > 1 ? "s" : ""}...`);

      try {
        const newItems: ProcessedItem[] = [];
        let count = 0;

        for (const file of validFiles) {
          count++;
          setUploadProgressText(
            validFiles.length > 1
              ? `Analyzing ${file.name} (${count}/${validFiles.length})...`
              : `Analyzing ${file.name}...`
          );

          const isVideo = /\.(mp4|mov|webm)$/i.test(file.name) || file.type.startsWith("video/");
          let dims = { width: 1376, height: 768 };

          if (isVideo) {
            dims = await new Promise<{ width: number; height: number }>((resolve) => {
              const video = document.createElement("video");
              video.preload = "metadata";
              const url = URL.createObjectURL(file);
              video.onloadedmetadata = () => {
                URL.revokeObjectURL(url);
                resolve({ width: video.videoWidth || 1280, height: video.videoHeight || 720 });
              };
              video.onerror = () => {
                URL.revokeObjectURL(url);
                resolve({ width: 1280, height: 720 });
              };
              video.src = url;
            });
          } else {
            dims = await getImageDimensions(file);
          }

          let autoBox = getScaledWatermark(dims.width, dims.height);
          let detResult: DetectionApiResponse | null = null;

          if (!isVideo) {
            try {
              const det = await detectWatermarkApi(file);
              if (det) {
                detResult = det;
                if (det.detected && det.bounding_box) {
                  autoBox = {
                    x:        det.bounding_box.x,
                    y:        det.bounding_box.y,
                    width:    det.bounding_box.width,
                    height:   det.bounding_box.height,
                    grow:     autoBox.grow,
                    strength: autoBox.strength,
                    tone:     autoBox.tone,
                  };
                }
              }
            } catch {
              // Server unavailable
            }
          }

          newItems.push({
            id: `${file.name}-${file.lastModified}-${Math.random().toString(36).slice(2, 7)}`,
            file,
            name: file.name,
            size: file.size,
            width: dims.width,
            height: dims.height,
            status: "pending",
            isVideo,
            box: autoBox,
            detection: detResult,
            isManualBox: false,
            isDetecting: false,
            originalUrl: URL.createObjectURL(file),
          });
        }

        setItems((prev) => [...prev, ...newItems]);
        if (!selectedId && newItems.length > 0) {
          setSelectedId(newItems[0].id);
        }
      } finally {
        setIsUploading(false);
      }
    },
    [selectedId]
  );

  // Global Drag and drop handlers with silver highlight
  const handleDragEnter = useCallback((e: React.DragEvent) => {
    e.preventDefault();
    e.stopPropagation();
    dragCounter.current += 1;
    if (e.dataTransfer.items && e.dataTransfer.items.length > 0) {
      setIsDragging(true);
    }
  }, []);

  const handleDragLeave = useCallback((e: React.DragEvent) => {
    e.preventDefault();
    e.stopPropagation();
    dragCounter.current -= 1;
    if (dragCounter.current <= 0) {
      setIsDragging(false);
      dragCounter.current = 0;
    }
  }, []);

  const handleDragOver = useCallback((e: React.DragEvent) => {
    e.preventDefault();
    e.stopPropagation();
  }, []);

  const onDrop = useCallback(
    (e: React.DragEvent) => {
      e.preventDefault();
      e.stopPropagation();
      setIsDragging(false);
      dragCounter.current = 0;
      if (e.dataTransfer.files && e.dataTransfer.files.length > 0) {
        handleFiles(e.dataTransfer.files);
      }
    },
    [handleFiles]
  );

  // Re-process a specific item with its custom box
  const processSingleItem = async (itemId: string, customBox?: WatermarkConfig) => {
    const item = items.find((it) => it.id === itemId);
    if (!item) return;

    // Auto reset 3.5x zoom back to full size so user can see before/after comparison
    setZoomCorner(false);

    setItems((prev) =>
      prev.map((it) => (it.id === itemId ? { ...it, status: "processing" } : it))
    );

    try {
      const boxToUse = customBox || item.box;
      if (item.isVideo) {
        const vRes = await processVideoFile(
          item.file,
          boxToUse.grow,
          boxToUse.tone || 0,
          "hybrid"
        );
        setItems((prev) =>
          prev.map((it) =>
            it.id === itemId
              ? {
                  ...it,
                  status: "done",
                  previewUrl: vRes.previewUrl,
                  blob: vRes.blob,
                  durationMs: vRes.durationMs,
                  engine: "Video Temporal Inpainter (Audio Preserved)",
                  box: boxToUse,
                }
              : it
          )
        );
      } else {
        const result = await processImageFile(
          item.file,
          boxToUse,
          exportFormat,
          quality,
          engineMode,
          item.isManualBox || false
        );

        setItems((prev) =>
          prev.map((it) =>
            it.id === itemId
              ? {
                  ...it,
                  status: "done",
                  width: result.width,
                  height: result.height,
                  previewUrl: result.previewUrl,
                  blob: result.blob,
                  durationMs: result.durationMs,
                  engine: result.engine,
                  box: boxToUse,
                }
              : it
          )
        );
        setShowTargetBox(false);
        setSplitPos(50);
      }
    } catch (err: any) {
      setItems((prev) =>
        prev.map((it) =>
          it.id === itemId ? { ...it, status: "error", error: err.message || "Failed" } : it
        )
      );
    }
  };

  // Process all pending items
  const processAll = async () => {
    if (isProcessing) return;
    setZoomCorner(false);
    setIsProcessing(true);

    const pending = items.filter((it) => it.status === "pending" || it.status === "error");

    for (const item of pending) {
      setItems((prev) =>
        prev.map((it) => (it.id === item.id ? { ...it, status: "processing" } : it))
      );

      try {
        if (item.isVideo) {
          const vRes = await processVideoFile(
            item.file,
            item.box.grow,
            item.box.tone || 0,
            "hybrid"
          );
          setItems((prev) =>
            prev.map((it) =>
              it.id === item.id
                ? {
                    ...it,
                    status: "done",
                    previewUrl: vRes.previewUrl,
                    blob: vRes.blob,
                    durationMs: vRes.durationMs,
                    engine: "Video Temporal Inpainter",
                  }
                : it
            )
          );
        } else {
          const result = await processImageFile(
            item.file,
            item.box,
            exportFormat,
            quality,
            engineMode,
            item.isManualBox || false
          );

          setItems((prev) =>
            prev.map((it) =>
              it.id === item.id
                ? {
                    ...it,
                    status: "done",
                    width: result.width,
                    height: result.height,
                    previewUrl: result.previewUrl,
                    blob: result.blob,
                    durationMs: result.durationMs,
                    engine: result.engine,
                  }
                : it
            )
          );
        }
      } catch (err: any) {
        setItems((prev) =>
          prev.map((it) =>
            it.id === item.id
              ? { ...it, status: "error", error: err.message || "Failed" }
              : it
          )
        );
      }
    }

    setIsProcessing(false);
    setShowTargetBox(false);
    setSplitPos(50);
  };

  // Apply current selected item's coordinates to all items
  const applyCoordinatesToAll = () => {
    if (!selectedItem) return;
    const box = selectedItem.box;

    setItems((prev) =>
      prev.map((it) => ({
        ...it,
        box: { ...box },
        status: it.status === "done" ? "pending" : it.status,
      }))
    );
  };

  // Download all as ZIP
  const downloadAllZip = async () => {
    const doneItems = items.filter((it) => it.status === "done" && it.blob);
    if (!doneItems.length) return;

    const zip = new JSZip();
    for (const item of doneItems) {
      const ext =
        exportFormat === "png"
          ? ".png"
          : exportFormat === "jpg"
          ? ".jpg"
          : item.name.substring(item.name.lastIndexOf("."));
      const baseName = item.name.substring(0, item.name.lastIndexOf("."));
      zip.file(`${baseName}_clean${ext}`, item.blob!);
    }

    const content = await zip.generateAsync({ type: "blob" });
    saveAs(content, "gemini_unmarked_batch.zip");
  };

  // Clear list
  const clearAll = () => {
    items.forEach((it) => {
      if (it.originalUrl) URL.revokeObjectURL(it.originalUrl);
      if (it.previewUrl) URL.revokeObjectURL(it.previewUrl);
    });
    setItems([]);
    setSelectedId(null);
  };

  // Remove single item from queue
  const removeItem = (id: string, e?: React.MouseEvent) => {
    e?.stopPropagation();
    const item = items.find((it) => it.id === id);
    if (item) {
      if (item.originalUrl) URL.revokeObjectURL(item.originalUrl);
      if (item.previewUrl) URL.revokeObjectURL(item.previewUrl);
    }
    const remaining = items.filter((it) => it.id !== id);
    setItems(remaining);
    if (selectedId === id) {
      setSelectedId(remaining.length > 0 ? remaining[0].id : null);
    }
  };

  // Update box parameter for current selected item
  const updateSelectedBox = (updates: Partial<WatermarkConfig>, markManual = false) => {
    if (!selectedItem) return;
    const newBox = { ...selectedItem.box, ...updates };

    setItems((prev) =>
      prev.map((it) =>
        it.id === selectedItem.id
          ? {
              ...it,
              box: newBox,
              isManualBox: markManual ? true : it.isManualBox,
            }
          : it
      )
    );
  };

  // Auto-detect / Find watermark using AI
  const findWatermark = async (itemId?: string) => {
    const targetId = itemId || selectedItem?.id;
    if (!targetId) return;
    const item = items.find((it) => it.id === targetId);
    if (!item || item.isVideo) return;

    setItems((prev) =>
      prev.map((it) => (it.id === targetId ? { ...it, isDetecting: true } : it))
    );

    try {
      const det = await detectWatermarkApi(item.file);
      if (det && det.detected && det.bounding_box) {
        setItems((prev) =>
          prev.map((it) =>
            it.id === targetId
              ? {
                  ...it,
                  isDetecting: false,
                  isManualBox: false,
                  detection: det,
                  box: {
                    ...it.box,
                    x: det.bounding_box.x,
                    y: det.bounding_box.y,
                    width: det.bounding_box.width,
                    height: det.bounding_box.height,
                  },
                }
              : it
          )
        );
      } else {
        const fb = getScaledWatermark(item.width, item.height);
        setItems((prev) =>
          prev.map((it) =>
            it.id === targetId
              ? {
                  ...it,
                  isDetecting: false,
                  isManualBox: false,
                  detection: det,
                  box: {
                    ...it.box,
                    x: fb.x,
                    y: fb.y,
                    width: fb.width,
                    height: fb.height,
                  },
                }
              : it
          )
        );
      }
    } catch {
      setItems((prev) =>
        prev.map((it) => (it.id === targetId ? { ...it, isDetecting: false } : it))
      );
    }
  };

  // Drag to move target box
  const handleBoxPointerDown = (e: React.PointerEvent) => {
    if (!selectedItem || selectedItem.isVideo) return;
    e.stopPropagation();
    e.preventDefault();

    const startClientX = e.clientX;
    const startClientY = e.clientY;
    const startBoxX = selectedItem.box.x;
    const startBoxY = selectedItem.box.y;
    const frameRect = imageFrameRef.current?.getBoundingClientRect();
    if (!frameRect || frameRect.width === 0 || frameRect.height === 0) return;

    const pxToImgX = selectedItem.width / frameRect.width;
    const pxToImgY = selectedItem.height / frameRect.height;

    const onPointerMove = (moveEvt: PointerEvent) => {
      const dx = (moveEvt.clientX - startClientX) * pxToImgX;
      const dy = (moveEvt.clientY - startClientY) * pxToImgY;
      const newX = Math.round(
        Math.max(0, Math.min(selectedItem.width - selectedItem.box.width, startBoxX + dx))
      );
      const newY = Math.round(
        Math.max(0, Math.min(selectedItem.height - selectedItem.box.height, startBoxY + dy))
      );
      updateSelectedBox({ x: newX, y: newY }, true);
    };

    const onPointerUp = () => {
      window.removeEventListener("pointermove", onPointerMove);
      window.removeEventListener("pointerup", onPointerUp);
    };

    window.addEventListener("pointermove", onPointerMove);
    window.addEventListener("pointerup", onPointerUp);
  };

  // Drag to resize target box (8 directions)
  const handleResizePointerDown = (
    e: React.PointerEvent,
    dir: "nw" | "ne" | "sw" | "se" | "n" | "s" | "w" | "e"
  ) => {
    if (!selectedItem || selectedItem.isVideo) return;
    e.stopPropagation();
    e.preventDefault();

    const startClientX = e.clientX;
    const startClientY = e.clientY;
    const startBox = { ...selectedItem.box };
    const frameRect = imageFrameRef.current?.getBoundingClientRect();
    if (!frameRect || frameRect.width === 0 || frameRect.height === 0) return;

    const pxToImgX = selectedItem.width / frameRect.width;
    const pxToImgY = selectedItem.height / frameRect.height;

    const onPointerMove = (moveEvt: PointerEvent) => {
      const dx = (moveEvt.clientX - startClientX) * pxToImgX;
      const dy = (moveEvt.clientY - startClientY) * pxToImgY;
      let newX = startBox.x;
      let newY = startBox.y;
      let newW = startBox.width;
      let newH = startBox.height;

      if (dir.includes("w")) {
        const rightEdge = startBox.x + startBox.width;
        newX = Math.round(Math.max(0, Math.min(rightEdge - 16, startBox.x + dx)));
        newW = Math.round(rightEdge - newX);
      } else if (dir.includes("e")) {
        newW = Math.round(
          Math.max(16, Math.min(selectedItem.width - startBox.x, startBox.width + dx))
        );
      }

      if (dir.includes("n")) {
        const bottomEdge = startBox.y + startBox.height;
        newY = Math.round(Math.max(0, Math.min(bottomEdge - 16, startBox.y + dy)));
        newH = Math.round(bottomEdge - newY);
      } else if (dir.includes("s")) {
        newH = Math.round(
          Math.max(16, Math.min(selectedItem.height - startBox.y, startBox.height + dy))
        );
      }

      updateSelectedBox({ x: newX, y: newY, width: newW, height: newH }, true);
    };

    const onPointerUp = () => {
      window.removeEventListener("pointermove", onPointerMove);
      window.removeEventListener("pointerup", onPointerUp);
    };

    window.addEventListener("pointermove", onPointerMove);
    window.addEventListener("pointerup", onPointerUp);
  };

  // Click on canvas to move box center
  const handleImageCanvasClick = (e: React.MouseEvent<HTMLDivElement>) => {
    if (!selectedItem || selectedItem.isVideo) return;
    const frameRect = imageFrameRef.current?.getBoundingClientRect();
    if (!frameRect || frameRect.width === 0 || frameRect.height === 0) return;

    const clickX = (e.clientX - frameRect.left) / frameRect.width;
    const clickY = (e.clientY - frameRect.top) / frameRect.height;
    const newX = Math.round(
      Math.max(
        0,
        Math.min(
          selectedItem.width - selectedItem.box.width,
          clickX * selectedItem.width - selectedItem.box.width / 2
        )
      )
    );
    const newY = Math.round(
      Math.max(
        0,
        Math.min(
          selectedItem.height - selectedItem.box.height,
          clickY * selectedItem.height - selectedItem.box.height / 2
        )
      )
    );
    updateSelectedBox({ x: newX, y: newY }, true);
  };

  const totalDone = items.filter((it) => it.status === "done").length;
  const progressPercent = items.length > 0 ? Math.round((totalDone / items.length) * 100) : 0;

  return (
    <div
      onDragEnter={handleDragEnter}
      onDragLeave={handleDragLeave}
      onDragOver={handleDragOver}
      onDrop={onDrop}
      className="min-h-screen bg-[#09090b] text-zinc-100 flex flex-col font-sans relative overflow-x-hidden"
    >
      {/* Full-window Silver Frosted Drag & Drop Overlay */}
      {isDragging && (
        <div className="fixed inset-0 z-50 pointer-events-none bg-gradient-to-br from-white/25 via-zinc-100/15 to-slate-200/25 backdrop-blur-md border-4 border-dashed border-white/70 flex flex-col items-center justify-center gap-4 text-white shadow-2xl animate-silver-pulse">
          <div className="w-20 h-20 rounded-3xl bg-white/20 border border-white/40 shadow-inner flex items-center justify-center text-white backdrop-blur-lg">
            <Upload className="w-10 h-10 animate-bounce" />
          </div>
          <div className="text-center space-y-1">
            <h3 className="text-2xl font-bold tracking-tight text-white drop-shadow-md">
              Drop images or videos to load
            </h3>
            <p className="text-sm font-medium text-white/80">
              Automatic Gemini watermark detection and optical restoration
            </p>
          </div>
        </div>
      )}

      {/* Sleek Uploading / Initializing Loading Screen */}
      {isUploading && (
        <div className="fixed inset-0 z-50 bg-black/75 backdrop-blur-md flex flex-col items-center justify-center gap-4 text-white animate-in fade-in duration-200">
          <div className="relative flex items-center justify-center">
            <div className="w-16 h-16 rounded-2xl border-2 border-indigo-500/30 border-t-indigo-400 animate-spin" />
            <Sparkles className="w-6 h-6 text-indigo-400 absolute animate-pulse" />
          </div>
          <div className="text-center space-y-1.5">
            <h4 className="text-base font-semibold text-zinc-100">{uploadProgressText}</h4>
            <p className="text-xs text-zinc-400 font-mono">Scanning optical watermark signatures...</p>
          </div>
        </div>
      )}

      {/* Top Header */}
      <header className="border-b border-zinc-800/80 bg-zinc-950/80 backdrop-blur sticky top-0 z-30 px-6 py-3.5 flex items-center justify-between">
        <div className="flex items-center gap-3">
          <span className="text-base font-semibold tracking-tight text-white select-none">
            gemini unmark
          </span>
          <span className="text-[11px] text-zinc-500 font-mono hidden sm:inline">
            / watermark remover
          </span>
        </div>

        <div className="flex items-center gap-3">
          {/* Subtle status indicator */}
          <div className="flex items-center gap-2 text-xs text-zinc-400 bg-zinc-900/90 border border-zinc-800 px-2.5 py-1 rounded-md font-mono">
            <span
              className={`w-1.5 h-1.5 rounded-full ${
                lamaServerAvailable ? "bg-emerald-400 shadow-[0_0_6px_rgba(52,211,153,0.7)]" : "bg-zinc-500"
              }`}
            />
            <span className="text-[11px]">
              {lamaServerAvailable ? "LaMa AI" : "Browser"}
            </span>
          </div>

          <button
            onClick={() => setShowSettings(!showSettings)}
            className={`p-1.5 rounded-md border transition ${
              showSettings
                ? "bg-zinc-800 text-white border-zinc-700"
                : "text-zinc-400 border-zinc-800 hover:text-zinc-200 hover:bg-zinc-900"
            }`}
            title="Settings"
          >
            <Settings className="w-4 h-4" />
          </button>

          <a
            href="https://github.com"
            target="_blank"
            rel="noreferrer"
            className="p-1.5 rounded-md border border-zinc-800 text-zinc-400 hover:text-zinc-200 hover:bg-zinc-900 transition"
            title="Source Code"
          >
            <Code2 className="w-4 h-4" />
          </a>
        </div>
      </header>

      {/* Main Container */}
      <main className="flex-1 max-w-7xl w-full mx-auto p-4 sm:p-6 flex flex-col gap-6">
        {/* Hidden Global File Input */}
        <input
          ref={fileInputRef}
          type="file"
          multiple
          accept="image/*,video/mp4,video/quicktime,video/webm"
          className="hidden"
          onChange={(e) => {
            if (e.target.files && e.target.files.length > 0) {
              handleFiles(e.target.files);
            }
            e.target.value = "";
          }}
        />

        {/* Global Export Settings Drawer */}
        {showSettings && (
          <div className="bg-zinc-900/90 border border-zinc-800 rounded-xl p-4 shadow-xl flex flex-col gap-4 text-xs animate-in fade-in duration-150">
            <div className="flex items-center justify-between border-b border-zinc-800 pb-2.5">
              <span className="font-medium text-zinc-200">Settings</span>
              <button
                onClick={() => setShowSettings(false)}
                className="text-zinc-500 hover:text-zinc-300 text-sm"
              >
                ✕
              </button>
            </div>

            <div className="grid grid-cols-1 sm:grid-cols-3 gap-4">
              <div>
                <label className="block text-zinc-400 mb-1">AI Engine</label>
                <select
                  value={engineMode}
                  onChange={(e) => setEngineMode(e.target.value as any)}
                  className="w-full bg-zinc-950 border border-zinc-800 rounded-md px-2.5 py-1.5 text-zinc-200 focus:outline-none focus:border-zinc-600"
                >
                  <option value="auto">
                    Auto ({lamaServerAvailable ? "LaMa AI" : "Browser"})
                  </option>
                  <option value="lama" disabled={!lamaServerAvailable}>
                    LaMa AI (Local Server)
                  </option>
                  <option value="client">Browser Client (Offline)</option>
                </select>
              </div>

              <div>
                <label className="block text-zinc-400 mb-1">
                  Export Format {exportFormat === "jpg" && `(${Math.round(quality * 100)}% Quality)`}
                </label>
                <div className="flex gap-2">
                  <select
                    value={exportFormat}
                    onChange={(e) => setExportFormat(e.target.value as any)}
                    className="flex-1 bg-zinc-950 border border-zinc-800 rounded-md px-2.5 py-1.5 text-zinc-200 focus:outline-none focus:border-zinc-600"
                  >
                    <option value="keep">Same as Original</option>
                    <option value="png">PNG (Lossless)</option>
                    <option value="jpg">JPG (High Quality)</option>
                  </select>
                  {exportFormat === "jpg" && (
                    <input
                      type="number"
                      min="50"
                      max="100"
                      value={Math.round(quality * 100)}
                      onChange={(e) => setQuality((parseInt(e.target.value) || 95) / 100)}
                      className="w-16 bg-zinc-950 border border-zinc-800 rounded-md px-2 py-1.5 text-zinc-200"
                      title="JPEG Quality"
                    />
                  )}
                </div>
              </div>

              <div>
                <label className="block text-zinc-400 mb-1">Watermark Preset</label>
                <div className="text-zinc-400 bg-zinc-950/80 border border-zinc-800 px-2.5 py-1.5 rounded-md font-mono text-[11px]">
                  X: {DEFAULT_PRESET.x}, Y: {DEFAULT_PRESET.y}, {DEFAULT_PRESET.width}×{DEFAULT_PRESET.height}px
                </div>
              </div>
            </div>

            {/* Custom Backend URL */}
            <div className="pt-3 border-t border-zinc-800 flex flex-wrap items-center justify-between gap-3">
              <div className="flex-1 min-w-[280px]">
                <label className="block text-zinc-400 mb-1">
                  Backend API Endpoint (Optional: Hugging Face / Render / Local)
                </label>
                <div className="flex items-center gap-2">
                  <input
                    type="text"
                    value={customApiUrl}
                    onChange={(e) => {
                      setCustomApiUrl(e.target.value);
                      setApiBaseUrl(e.target.value);
                    }}
                    placeholder="http://127.0.0.1:8000"
                    className="flex-1 bg-zinc-950 border border-zinc-800 rounded-md px-2.5 py-1.5 text-zinc-200 font-mono text-[11px] focus:outline-none focus:border-zinc-600"
                  />
                  <button
                    onClick={async () => {
                      const res = await checkLocalLamaServer(customApiUrl);
                      setLamaServerAvailable(res.available);
                    }}
                    className="px-3 py-1.5 rounded-md bg-zinc-800 hover:bg-zinc-700 text-zinc-300 border border-zinc-700 text-xs font-medium"
                  >
                    Test
                  </button>
                </div>
              </div>
              <div className="text-[11px] text-zinc-500">
                {lamaServerAvailable ? (
                  <span className="text-emerald-400 font-medium">● Connected</span>
                ) : (
                  <span>○ Offline</span>
                )}
              </div>
            </div>

            {/* Advanced Controls Toggle */}
            <div className="pt-3 border-t border-zinc-800 flex items-center justify-between">
              <div>
                <span className="font-medium text-zinc-300">Advanced Controls</span>
                <p className="text-[11px] text-zinc-500">Manual X, Y, padding, and tone adjustment sliders</p>
              </div>
              <button
                type="button"
                onClick={() => {
                  setEnableAdvancedControls(!enableAdvancedControls);
                }}
                className={`px-3 py-1 rounded-md text-xs font-medium border transition ${
                  enableAdvancedControls
                    ? "bg-zinc-800 text-white border-zinc-600"
                    : "bg-zinc-950 text-zinc-500 border-zinc-800 hover:text-zinc-300"
                }`}
              >
                {enableAdvancedControls ? "Enabled" : "Disabled (Hidden)"}
              </button>
            </div>
          </div>
        )}

        {/* Dropzone Area */}
        {items.length === 0 ? (
          <div
            onDragOver={(e) => e.preventDefault()}
            onDrop={onDrop}
            onClick={() => {
              if (fileInputRef.current) {
                fileInputRef.current.value = "";
                fileInputRef.current.click();
              }
            }}
            className="border-2 border-dashed border-zinc-800 hover:border-zinc-500 rounded-2xl p-12 text-center bg-zinc-900/30 hover:bg-zinc-900/60 hover:shadow-[0_0_30px_rgba(255,255,255,0.06)] cursor-pointer transition flex flex-col items-center justify-center gap-3 my-auto min-h-[360px]"
          >
            <div className="w-12 h-12 rounded-xl bg-zinc-900 border border-zinc-800 flex items-center justify-center text-zinc-400">
              <Upload className="w-5 h-5" />
            </div>
            <div>
              <h2 className="text-base font-medium text-zinc-200">
                Drop Gemini or Imagen images here
              </h2>
              <p className="text-xs text-zinc-500 mt-1">
                Batch processing supported · Images & Videos (1K, 2K, 4K, MP4, WebM)
              </p>
            </div>
            <button
              type="button"
              className="mt-2 px-4 py-2 rounded-lg bg-white hover:bg-zinc-200 text-zinc-950 font-medium text-xs transition shadow-sm"
            >
              Select files
            </button>
          </div>
        ) : (
          <div className="grid grid-cols-1 lg:grid-cols-12 gap-5 items-start">
            {/* LEFT: Image Viewer Canvas (lg:col-span-8) */}
            {selectedItem && (
              <div className="lg:col-span-8 bg-zinc-900/50 border border-zinc-800/80 rounded-2xl p-4 shadow-xl flex flex-col gap-3">
                {/* Image Top Info Bar */}
                <div className="flex items-center justify-between border-b border-zinc-800/80 pb-2.5">
                  <div className="flex items-center gap-2.5 min-w-0">
                    <span className="text-xs font-medium text-zinc-200 truncate max-w-[200px] sm:max-w-md" title={selectedItem.name}>
                      {selectedItem.name}
                    </span>
                    {selectedItem.width > 0 && (
                      <span className="text-[10px] font-mono bg-zinc-800/80 px-1.5 py-0.5 rounded text-zinc-400 shrink-0">
                        {selectedItem.width}×{selectedItem.height}
                      </span>
                    )}
                    {selectedItem.durationMs && (
                      <span className="text-[10px] text-zinc-400 font-mono shrink-0">
                        {selectedItem.durationMs}ms
                      </span>
                    )}
                    {selectedItem.engine && (
                      <span className="text-[10px] font-mono text-emerald-400/90 bg-emerald-500/10 px-1.5 py-0.5 rounded border border-emerald-500/20 shrink-0">
                        {selectedItem.engine === "LaMa Neural AI" ? "LaMa" : "Browser"}
                      </span>
                    )}
                  </div>

                  <div className="flex items-center gap-2 shrink-0">
                    {/* Up / Down navigation arrows */}
                    {items.length > 1 && (
                      <div className="flex items-center gap-1 bg-zinc-950 px-1.5 py-0.5 rounded-md border border-zinc-800 text-[11px] text-zinc-400">
                        <span className="font-mono text-[10px]">
                          {items.findIndex((it) => it.id === selectedItem.id) + 1}/{items.length}
                        </span>
                        <div className="flex items-center">
                          <button
                            onClick={selectPrevImage}
                            className="p-0.5 hover:text-white rounded hover:bg-zinc-800 transition"
                            title="Previous image (Up arrow)"
                          >
                            <ChevronUp className="w-3.5 h-3.5" />
                          </button>
                          <button
                            onClick={selectNextImage}
                            className="p-0.5 hover:text-white rounded hover:bg-zinc-800 transition"
                            title="Next image (Down arrow)"
                          >
                            <ChevronDown className="w-3.5 h-3.5" />
                          </button>
                        </div>
                      </div>
                    )}

                    {/* View mode toggle tabs when cleaned image is available */}
                    {selectedItem.previewUrl && (
                      <div className="flex items-center gap-1 bg-zinc-950 p-0.5 rounded-md border border-zinc-800 shrink-0 text-[11px]">
                        <button
                          onClick={() => {
                            setSplitPos(50);
                            setShowTargetBox(false);
                          }}
                          className={`px-2 py-0.5 rounded font-medium transition flex items-center gap-1 ${
                            splitPos > 0 && splitPos < 100 && !showTargetBox
                              ? "bg-zinc-800 text-white shadow-sm"
                              : "text-zinc-400 hover:text-zinc-200"
                          }`}
                          title="Split comparison slider"
                        >
                          <ArrowRightLeft className="w-3 h-3" />
                          Compare
                        </button>
                        <button
                          onClick={() => {
                            setSplitPos(0);
                            setShowTargetBox(false);
                          }}
                          className={`px-2 py-0.5 rounded font-medium transition ${
                            splitPos === 0 && !showTargetBox
                              ? "bg-zinc-800 text-white shadow-sm"
                              : "text-zinc-400 hover:text-zinc-200"
                          }`}
                          title="View 100% Cleaned image"
                        >
                          Cleaned
                        </button>
                        <button
                          onClick={() => {
                            setSplitPos(100);
                            setShowTargetBox(false);
                          }}
                          className={`px-2 py-0.5 rounded font-medium transition ${
                            splitPos === 100 && !showTargetBox
                              ? "bg-zinc-800 text-white shadow-sm"
                              : "text-zinc-400 hover:text-zinc-200"
                          }`}
                          title="View 100% Original image"
                        >
                          Original
                        </button>
                      </div>
                    )}
                  </div>
                </div>

                {/* Viewer Canvas Area */}
                <div className="relative w-full h-[580px] bg-black/95 rounded-xl overflow-hidden select-none border border-zinc-850 flex items-center justify-center p-2">
                  {/* Inner Image Frame */}
                  <div
                    ref={imageFrameRef}
                    className={`relative inline-block max-w-full max-h-full transition-transform duration-200 ${
                      zoomCorner ? "scale-[3.5] origin-bottom-right" : ""
                    }`}
                    onClick={(e) => {
                      if ((e.target as HTMLElement).closest(".target-box-container")) return;
                      handleImageCanvasClick(e);
                    }}
                  >
                    {/* If Video File */}
                    {selectedItem.isVideo ? (
                      <video
                        src={selectedItem.previewUrl || selectedItem.originalUrl}
                        controls
                        autoPlay
                        loop
                        className="max-h-[550px] max-w-full w-auto h-auto block rounded-sm shadow-lg"
                      />
                    ) : (
                      <>
                        {/* Base Original Image */}
                        <img
                          src={selectedItem.originalUrl}
                          alt="Original"
                          className="max-h-[550px] max-w-full w-auto h-auto block select-none pointer-events-none rounded-sm"
                        />

                        {/* Cleaned Image Overlay with Split Slider */}
                        {selectedItem.previewUrl && (
                          <div
                            className="absolute inset-0 overflow-hidden pointer-events-none select-none z-10"
                            style={{
                              clipPath: `inset(0 0 0 ${splitPos}%)`,
                            }}
                          >
                            <img
                              src={selectedItem.previewUrl}
                              alt="Cleaned"
                              className="w-full h-full object-fill block select-none pointer-events-none rounded-sm"
                            />
                          </div>
                        )}

                        {/* Split Divider Handle */}
                        {selectedItem.previewUrl && !showTargetBox && (
                          <>
                            <div
                              className="absolute top-0 bottom-0 w-0.5 bg-white shadow-[0_0_8px_rgba(255,255,255,0.9)] z-20 flex items-center justify-center pointer-events-none"
                              style={{ left: `${splitPos}%` }}
                            >
                              <div className="w-6 h-6 rounded-full bg-white text-zinc-950 shadow-md flex items-center justify-center text-[10px] font-bold select-none border border-zinc-300">
                                ↔
                              </div>
                            </div>

                            <input
                              type="range"
                              min="0"
                              max="100"
                              value={splitPos}
                              onChange={(e) => setSplitPos(Number(e.target.value))}
                              className="absolute inset-0 w-full h-full opacity-0 cursor-ew-resize z-25"
                              title="Drag left/right to compare Before and After"
                            />
                          </>
                        )}

                        {/* Interactive Target Box: shown when uncleaned or when user clicks Adjust Box */}
                        {((!selectedItem.previewUrl) || showTargetBox) &&
                          selectedItem.width > 0 &&
                          selectedItem.height > 0 && (
                            <div
                              className="target-box-container absolute border border-red-500 bg-transparent hover:bg-red-500/5 shadow-[0_0_0_1px_rgba(0,0,0,0.5)] cursor-move select-none z-30 touch-none"
                              style={{
                                left: `${(selectedItem.box.x / selectedItem.width) * 100}%`,
                                top: `${(selectedItem.box.y / selectedItem.height) * 100}%`,
                                width: `${(selectedItem.box.width / selectedItem.width) * 100}%`,
                                height: `${(selectedItem.box.height / selectedItem.height) * 100}%`,
                              }}
                              onPointerDown={handleBoxPointerDown}
                            >
                              {/* Sleek Coordinates Badge */}
                              <div className="absolute -top-5 left-0 bg-black/85 text-zinc-300 text-[8.5px] px-1 py-0.2 rounded font-mono shadow whitespace-nowrap pointer-events-none flex items-center gap-1 border border-zinc-800">
                                <span className="text-white font-medium">
                                  {selectedItem.box.width}×{selectedItem.box.height}
                                </span>
                                <span className="text-zinc-500">
                                  ({selectedItem.box.x}, {selectedItem.box.y})
                                </span>
                                {selectedItem.isManualBox ? (
                                  <span className="text-amber-400 font-semibold text-[7.5px]">CUSTOM</span>
                                ) : selectedItem.detection?.detected ? (
                                  <span className="text-emerald-400 font-semibold text-[7.5px]">AI</span>
                                ) : (
                                  <span className="text-zinc-400 font-semibold text-[7.5px]">BOX</span>
                                )}
                              </div>

                              {/* 4 Small Crisp Corner Handles */}
                              <div
                                className="absolute -top-1 -left-1 w-2 h-2 bg-white border border-red-600 rounded-[1px] cursor-nwse-resize shadow-sm hover:scale-150 transition-transform"
                                onPointerDown={(e) => handleResizePointerDown(e, "nw")}
                                title="Drag to resize"
                              />
                              <div
                                className="absolute -top-1 -right-1 w-2 h-2 bg-white border border-red-600 rounded-[1px] cursor-nesw-resize shadow-sm hover:scale-150 transition-transform"
                                onPointerDown={(e) => handleResizePointerDown(e, "ne")}
                                title="Drag to resize"
                              />
                              <div
                                className="absolute -bottom-1 -left-1 w-2 h-2 bg-white border border-red-600 rounded-[1px] cursor-nesw-resize shadow-sm hover:scale-150 transition-transform"
                                onPointerDown={(e) => handleResizePointerDown(e, "sw")}
                                title="Drag to resize"
                              />
                              <div
                                className="absolute -bottom-1 -right-1 w-2 h-2 bg-white border border-red-600 rounded-[1px] cursor-nwse-resize shadow-sm hover:scale-150 transition-transform"
                                onPointerDown={(e) => handleResizePointerDown(e, "se")}
                                title="Drag to resize"
                              />

                              {/* Edge Hit-areas for resizing without visual clutter */}
                              <div
                                className="absolute -top-1 left-2 right-2 h-2 cursor-ns-resize hover:bg-red-400/30 transition-colors"
                                onPointerDown={(e) => handleResizePointerDown(e, "n")}
                              />
                              <div
                                className="absolute -bottom-1 left-2 right-2 h-2 cursor-ns-resize hover:bg-red-400/30 transition-colors"
                                onPointerDown={(e) => handleResizePointerDown(e, "s")}
                              />
                              <div
                                className="absolute top-2 bottom-2 -left-1 w-2 cursor-ew-resize hover:bg-red-400/30 transition-colors"
                                onPointerDown={(e) => handleResizePointerDown(e, "w")}
                              />
                              <div
                                className="absolute top-2 bottom-2 -right-1 w-2 cursor-ew-resize hover:bg-red-400/30 transition-colors"
                                onPointerDown={(e) => handleResizePointerDown(e, "e")}
                              />
                            </div>
                          )}
                      </>
                    )}

                    {/* High-Tech Futuristic Processing Experience */}
                    {selectedItem.status === "processing" && (
                      <div className="absolute inset-0 bg-black/65 backdrop-blur-xs flex flex-col items-center justify-center gap-4 z-40 text-white rounded-sm p-6 select-none overflow-hidden">
                        {/* Sweeping Laser Scanner Bar */}
                        <div className="absolute left-0 right-0 h-1 bg-gradient-to-r from-transparent via-cyan-400 to-transparent shadow-[0_0_18px_rgba(34,211,238,0.95)] animate-laser pointer-events-none z-30" />

                        {/* Targeted Holographic Reticle over Watermark Area */}
                        {selectedItem.box && (
                          <div
                            className="absolute border border-cyan-400/90 bg-cyan-500/15 backdrop-blur-2xs shadow-[0_0_25px_rgba(34,211,238,0.5)] pointer-events-none z-35 animate-pulse"
                            style={{
                              left: `${(selectedItem.box.x / selectedItem.width) * 100}%`,
                              top: `${(selectedItem.box.y / selectedItem.height) * 100}%`,
                              width: `${(selectedItem.box.width / selectedItem.width) * 100}%`,
                              height: `${(selectedItem.box.height / selectedItem.height) * 100}%`,
                            }}
                          >
                            <div className="absolute -top-1.5 -left-1.5 w-3 h-3 border-t-2 border-l-2 border-cyan-300" />
                            <div className="absolute -top-1.5 -right-1.5 w-3 h-3 border-t-2 border-r-2 border-cyan-300" />
                            <div className="absolute -bottom-1.5 -left-1.5 w-3 h-3 border-b-2 border-l-2 border-cyan-300" />
                            <div className="absolute -bottom-1.5 -right-1.5 w-3 h-3 border-b-2 border-r-2 border-cyan-300" />
                            <div className="absolute inset-0 flex items-center justify-center">
                              <Sparkles className="w-4 h-4 text-cyan-300 animate-spin" />
                            </div>
                          </div>
                        )}

                        {/* Central HUD Card */}
                        <div className="relative flex flex-col items-center gap-3.5 bg-zinc-950/85 border border-zinc-800/90 rounded-2xl p-5 shadow-2xl backdrop-blur-md max-w-xs w-full text-center">
                          <div className="relative flex items-center justify-center">
                            <div className="w-14 h-14 rounded-full border border-cyan-500/30 animate-ping absolute" />
                            <div className="w-12 h-12 rounded-full border-2 border-dashed border-cyan-400/60 animate-radar" />
                            <div className="w-9 h-9 rounded-xl bg-zinc-900 border border-cyan-400/50 flex items-center justify-center shadow-[0_0_15px_rgba(34,211,238,0.5)]">
                              <Sparkles className="w-4 h-4 text-cyan-300 animate-pulse" />
                            </div>
                          </div>

                          <div className="flex flex-col items-center gap-1">
                            <span className="text-xs font-semibold tracking-wider uppercase text-zinc-100 flex items-center gap-1.5">
                              <span className="w-1.5 h-1.5 rounded-full bg-cyan-400 shadow-[0_0_8px_rgba(34,211,238,1)] animate-ping" />
                              Optical Neural Restorer
                            </span>
                            <p className="text-[11px] text-cyan-300/90 font-mono transition-all duration-300 min-h-[1.25rem]">
                              {processingSteps[procStepIdx]}
                            </p>
                          </div>

                          {/* Shimmering Progress Indicator */}
                          <div className="w-full h-1 bg-zinc-800 rounded-full overflow-hidden border border-zinc-700/60 relative">
                            <div className="absolute inset-0 w-1/2 bg-gradient-to-r from-transparent via-cyan-400 to-transparent animate-shimmer" />
                          </div>
                        </div>
                      </div>
                    )}
                  </div>

                  {/* Discreet Viewer Badges */}
                  {selectedItem.previewUrl && (
                    <>
                      <span className="absolute top-2.5 left-2.5 bg-zinc-950/85 backdrop-blur text-zinc-400 text-[10px] px-2 py-0.5 rounded font-mono border border-zinc-800 z-10 pointer-events-none">
                        Original (Before)
                      </span>
                      <span className="absolute top-2.5 right-2.5 bg-zinc-950/85 backdrop-blur text-emerald-400 text-[10px] px-2 py-0.5 rounded font-mono border border-zinc-800 z-10 pointer-events-none font-medium">
                        Cleaned (After)
                      </span>
                    </>
                  )}
                </div>
              </div>
            )}

            {/* RIGHT: Consolidated Sidebar for Controls, Tools & Queue (lg:col-span-4) */}
            <div className="lg:col-span-4 flex flex-col gap-4">
              {/* Card 1: Action Controls & Tools */}
              {selectedItem && (
                <div className="bg-zinc-900/50 border border-zinc-800/80 rounded-2xl p-4 shadow-xl flex flex-col gap-3.5">
                  {/* Summary Header */}
                  <div className="flex items-center justify-between border-b border-zinc-800/80 pb-2.5">
                    <span className="text-xs font-medium text-zinc-200">Actions & Options</span>
                    <span className="text-[11px] text-zinc-400">
                      {items.length} {items.length === 1 ? "image" : "images"} ·{" "}
                      <span className={totalDone === items.length ? "text-emerald-400 font-medium" : "text-zinc-300"}>
                        {totalDone} cleaned
                      </span>
                    </span>
                  </div>

                  {/* Watermark Auto-Detection Badge */}
                  {selectedItem.detection?.detected ? (
                    <div className="flex items-center justify-between px-3 py-2 rounded-xl bg-zinc-950/70 border border-zinc-800 text-[11px] font-mono shadow-inner">
                      <div className="flex items-center gap-1.5 text-zinc-200">
                        <Sparkles className="w-3.5 h-3.5 text-amber-400 shrink-0" />
                        <span className="font-semibold text-zinc-100">
                          {selectedItem.detection.variant === "dual_sparkle"
                            ? "Dual Sparkle"
                            : selectedItem.detection.variant === "single_large"
                            ? "Large Star"
                            : "Small Star"}
                        </span>
                        <span className="text-zinc-600">·</span>
                        <span className="capitalize text-zinc-400">
                          {selectedItem.detection.corner?.replace("-", " ") || "Bottom Right"}
                        </span>
                      </div>
                      <div className="flex items-center gap-1.5 text-emerald-400">
                        <span className="capitalize text-zinc-400">{selectedItem.detection.polarity || "Light"}</span>
                        <span className="text-zinc-600">·</span>
                        <span>{Math.round((selectedItem.detection.confidence || 0) * 100)}%</span>
                      </div>
                    </div>
                  ) : (
                    <div className="flex items-center justify-between px-3 py-2 rounded-xl bg-zinc-950/40 border border-zinc-850 text-[11px] text-zinc-400 font-mono">
                      <span className="flex items-center gap-1.5">
                        <Sparkles className="w-3.5 h-3.5 text-zinc-500" />
                        {selectedItem.isVideo ? "Video Watermark Tracker" : "No Watermark Detected"}
                      </span>
                      <span className="text-zinc-500">Corner Box</span>
                    </div>
                  )}

                  {/* Current Image Main Action */}
                  <div className="flex flex-col gap-2.5">
                    {selectedItem.status === "pending" && (
                      <>
                        <div className="grid grid-cols-2 gap-2">
                          <button
                            onClick={() => findWatermark(selectedItem.id)}
                            disabled={selectedItem.isDetecting || isProcessing}
                            className="py-2.5 px-3 rounded-lg bg-zinc-800 hover:bg-zinc-700 text-zinc-200 border border-zinc-700 font-medium text-xs transition flex items-center justify-center gap-1.5 shadow-sm"
                            title="Auto-detect watermark location using AI"
                          >
                            {selectedItem.isDetecting ? (
                              <>
                                <Loader2 className="w-3.5 h-3.5 animate-spin" />
                                <span>Scanning...</span>
                              </>
                            ) : (
                              <>
                                <Crosshair className="w-3.5 h-3.5 text-red-400" />
                                <span>Find Watermark</span>
                              </>
                            )}
                          </button>

                          <button
                            onClick={() => processSingleItem(selectedItem.id)}
                            disabled={isProcessing || selectedItem.isDetecting}
                            className="py-2.5 px-3 rounded-lg bg-white hover:bg-zinc-200 text-zinc-950 font-semibold text-xs transition shadow-sm flex items-center justify-center gap-1.5"
                          >
                            <Sparkles className="w-3.5 h-3.5 text-zinc-950" />
                            <span>{selectedItem.isVideo ? "Clean Video" : "Clean Image"}</span>
                          </button>
                        </div>

                        <div className="text-[11px] text-zinc-400 bg-zinc-950/70 border border-zinc-850 px-3 py-2 rounded-lg flex items-center justify-between">
                          <span className="flex items-center gap-1.5">
                            <span className="w-1.5 h-1.5 rounded-full bg-red-400 animate-pulse" />
                            <span>Drag or resize the red box on image</span>
                          </span>
                          {selectedItem.isManualBox ? (
                            <button
                              onClick={() => findWatermark(selectedItem.id)}
                              className="text-amber-400 hover:text-amber-300 font-mono text-[10px] underline"
                              title="Reset back to AI detection"
                            >
                              Reset to AI
                            </button>
                          ) : selectedItem.detection?.detected ? (
                            <span className="text-emerald-400 font-mono text-[10px]">AI Auto-Box</span>
                          ) : (
                            <span className="text-zinc-500 font-mono text-[10px]">Manual Corner</span>
                          )}
                        </div>
                      </>
                    )}

                    {selectedItem.status === "processing" && (
                      <button
                        disabled
                        className="w-full py-2.5 rounded-lg bg-zinc-800 text-zinc-400 font-medium text-xs flex items-center justify-center gap-2 cursor-not-allowed"
                      >
                        <Loader2 className="w-3.5 h-3.5 animate-spin" />
                        Cleaning in progress...
                      </button>
                    )}

                    {selectedItem.blob && (
                      <div className="flex flex-col gap-2">
                        <div className="flex gap-2">
                          <button
                            onClick={() => saveAs(selectedItem.blob!, `clean_${selectedItem.name}`)}
                            className="flex-1 py-2.5 rounded-lg bg-white hover:bg-zinc-200 text-zinc-950 font-semibold text-xs flex items-center justify-center gap-1.5 transition shadow-sm"
                          >
                            <Download className="w-3.5 h-3.5" />
                            Download {selectedItem.isVideo ? "video" : "image"}
                          </button>
                          <button
                            onClick={() => {
                              setShowTargetBox(!showTargetBox);
                              setEditorMode("adjust");
                            }}
                            className={`px-3 py-2.5 rounded-lg text-xs font-medium transition border flex items-center gap-1 ${
                              showTargetBox && editorMode === "adjust"
                                ? "bg-zinc-800 text-white border-zinc-600"
                                : "bg-zinc-900 hover:bg-zinc-800 text-zinc-300 border-zinc-700"
                            }`}
                            title="Show red box to adjust location and re-clean"
                          >
                            <Crosshair className="w-3.5 h-3.5 text-red-400" />
                            Adjust Box
                          </button>
                          <button
                            onClick={() => processSingleItem(selectedItem.id)}
                            disabled={isProcessing}
                            className="px-3 py-2.5 rounded-lg bg-zinc-800 hover:bg-zinc-700 text-zinc-300 font-medium text-xs transition border border-zinc-700"
                            title="Re-clean watermark"
                          >
                            Re-clean
                          </button>
                        </div>
                      </div>
                    )}

                    {/* Batch Processing Actions */}
                    <div className="pt-2 border-t border-zinc-800/80 flex flex-col gap-2">
                      <button
                        onClick={processAll}
                        disabled={isProcessing || totalDone === items.length}
                        className={`w-full py-2 rounded-lg text-xs font-medium flex items-center justify-center gap-2 transition ${
                          isProcessing
                            ? "bg-zinc-800 text-zinc-500 cursor-not-allowed"
                            : totalDone === items.length
                            ? "bg-zinc-800/60 text-zinc-500 cursor-default"
                            : "bg-zinc-800 hover:bg-zinc-700 text-zinc-200 border border-zinc-700"
                        }`}
                      >
                        {isProcessing ? (
                          <>
                            <Loader2 className="w-3.5 h-3.5 animate-spin" />
                            Processing ({progressPercent}%)
                          </>
                        ) : totalDone === items.length ? (
                          <>
                            <CheckCircle2 className="w-3.5 h-3.5 text-emerald-400" />
                            All cleaned
                          </>
                        ) : (
                          <>Clean all images ({items.length - totalDone} ready)</>
                        )}
                      </button>

                      {totalDone > 0 && (
                        <button
                          onClick={downloadAllZip}
                          className="w-full py-2 rounded-lg bg-zinc-800 hover:bg-zinc-700 text-zinc-200 text-xs font-medium flex items-center justify-center gap-1.5 transition border border-zinc-700"
                        >
                          <FileArchive className="w-3.5 h-3.5" />
                          Download All (ZIP)
                        </button>
                      )}
                    </div>
                  </div>

                  {/* Viewer Tools Toolbar */}
                  <div className="pt-2.5 border-t border-zinc-800/80 flex flex-col gap-2">
                    <span className="text-[11px] font-medium text-zinc-400">Viewer Tools</span>
                    <div className="grid grid-cols-2 gap-2">
                      <button
                        onClick={() => setZoomCorner(!zoomCorner)}
                        className={`py-1.5 px-2.5 rounded-lg border text-xs transition flex items-center justify-center gap-1.5 ${
                          zoomCorner
                            ? "bg-zinc-800 border-zinc-600 text-white"
                            : "bg-zinc-950/60 border-zinc-800 text-zinc-400 hover:text-zinc-200 hover:bg-zinc-900"
                        }`}
                      >
                        <Maximize2 className="w-3.5 h-3.5" />
                        {zoomCorner ? "Full view" : "Zoom 3.5×"}
                      </button>

                      <button
                        onClick={() => setShowTargetBox(!showTargetBox)}
                        className={`py-1.5 px-2.5 rounded-lg border text-xs transition flex items-center justify-center gap-1.5 ${
                          showTargetBox
                            ? "bg-red-500/10 border-red-500/40 text-red-400"
                            : "bg-zinc-950/60 border-zinc-800 text-zinc-400 hover:text-zinc-200 hover:bg-zinc-900"
                        }`}
                        title="Toggle target box overlay"
                      >
                        <Crosshair className="w-3.5 h-3.5" />
                        Target box
                      </button>
                    </div>
                  </div>

                  {/* Advanced Coordinates & Fine-tuning (Only if enabled in Settings) */}
                  {enableAdvancedControls && (
                    <div className="pt-2.5 border-t border-zinc-800/80 flex flex-col gap-3">
                      <div className="flex items-center justify-between">
                        <div className="flex items-center gap-1.5 text-xs font-medium text-zinc-200">
                          <Sliders className="w-3.5 h-3.5 text-zinc-400" />
                          Advanced Coordinates
                        </div>
                        <span className="text-[10px] text-zinc-500 font-mono">
                          {selectedItem.width}×{selectedItem.height}
                        </span>
                      </div>

                      <div className="flex flex-col gap-2.5 text-xs">
                        {/* X Position */}
                        <div>
                          <div className="flex justify-between text-zinc-400 mb-1 text-[11px]">
                            <span>X Position</span>
                            <span className="font-mono text-zinc-200">{selectedItem.box.x} px</span>
                          </div>
                          <div className="flex items-center gap-2">
                            <input
                              type="range"
                              min="0"
                              max={Math.max(100, selectedItem.width - selectedItem.box.width)}
                              value={selectedItem.box.x}
                              onChange={(e) => updateSelectedBox({ x: Number(e.target.value) })}
                              className="flex-1 accent-white"
                            />
                            <input
                              type="number"
                              value={selectedItem.box.x}
                              onChange={(e) =>
                                updateSelectedBox({ x: parseInt(e.target.value) || 0 })
                              }
                              className="w-14 bg-zinc-950 border border-zinc-800 rounded px-1.5 py-0.5 text-right text-zinc-200 font-mono text-[11px]"
                            />
                          </div>
                        </div>

                        {/* Y Position */}
                        <div>
                          <div className="flex justify-between text-zinc-400 mb-1 text-[11px]">
                            <span>Y Position</span>
                            <span className="font-mono text-zinc-200">{selectedItem.box.y} px</span>
                          </div>
                          <div className="flex items-center gap-2">
                            <input
                              type="range"
                              min="0"
                              max={Math.max(100, selectedItem.height - selectedItem.box.height)}
                              value={selectedItem.box.y}
                              onChange={(e) => updateSelectedBox({ y: Number(e.target.value) })}
                              className="flex-1 accent-white"
                            />
                            <input
                              type="number"
                              value={selectedItem.box.y}
                              onChange={(e) =>
                                updateSelectedBox({ y: parseInt(e.target.value) || 0 })
                              }
                              className="w-14 bg-zinc-950 border border-zinc-800 rounded px-1.5 py-0.5 text-right text-zinc-200 font-mono text-[11px]"
                            />
                          </div>
                        </div>

                        {/* Size */}
                        <div>
                          <div className="flex justify-between text-zinc-400 mb-1 text-[11px]">
                            <span>Size (W × H)</span>
                            <span className="font-mono text-zinc-200">
                              {selectedItem.box.width} × {selectedItem.box.height} px
                            </span>
                          </div>
                          <div className="flex items-center gap-2">
                            <input
                              type="range"
                              min="16"
                              max={Math.max(250, Math.round(selectedItem.width * 0.3))}
                              value={selectedItem.box.width}
                              onChange={(e) => {
                                const val = Number(e.target.value);
                                updateSelectedBox({ width: val, height: val });
                              }}
                              className="flex-1 accent-white"
                            />
                            <input
                              type="number"
                              value={selectedItem.box.width}
                              onChange={(e) => {
                                const val = parseInt(e.target.value) || 50;
                                updateSelectedBox({ width: val, height: val });
                              }}
                              className="w-14 bg-zinc-950 border border-zinc-800 rounded px-1.5 py-0.5 text-right text-zinc-200 font-mono text-[11px]"
                            />
                          </div>
                        </div>

                        {/* Mask Padding */}
                        <div>
                          <div className="flex justify-between text-zinc-400 mb-1 text-[11px]">
                            <span>Padding Expansion</span>
                            <span className="font-mono text-zinc-200">
                              +{selectedItem.box.grow} px
                            </span>
                          </div>
                          <div className="flex items-center gap-2">
                            <input
                              type="range"
                              min="0"
                              max="8"
                              value={selectedItem.box.grow}
                              onChange={(e) => updateSelectedBox({ grow: Number(e.target.value) })}
                              className="flex-1 accent-white"
                            />
                            <span className="text-[10px] text-zinc-500 w-12 text-right font-mono">
                              {selectedItem.box.grow} px
                            </span>
                          </div>
                        </div>

                        {/* Tone Adjustment (Lighten / Darken) */}
                        <div>
                          <div className="flex justify-between text-zinc-400 mb-1 text-[11px]">
                            <span>Tone (Lighten / Darken)</span>
                            <span
                              className={`font-mono text-[11px] ${
                                (selectedItem.box.tone || 0) > 0
                                  ? "text-amber-300"
                                  : (selectedItem.box.tone || 0) < 0
                                  ? "text-blue-300"
                                  : "text-zinc-200"
                              }`}
                            >
                              {(selectedItem.box.tone || 0) > 0
                                ? `+${selectedItem.box.tone}% Light`
                                : (selectedItem.box.tone || 0) < 0
                                ? `${selectedItem.box.tone}% Dark`
                                : "0% Neutral"}
                            </span>
                          </div>
                          <div className="flex items-center gap-2">
                            <input
                              type="range"
                              min="-50"
                              max="50"
                              step="1"
                              value={selectedItem.box.tone || 0}
                              onChange={(e) => updateSelectedBox({ tone: Number(e.target.value) })}
                              className="flex-1 accent-white"
                            />
                            <button
                              onClick={() => updateSelectedBox({ tone: 0 })}
                              className="text-[10px] text-zinc-500 hover:text-zinc-300 w-12 text-right font-mono"
                              title="Reset tone to 0% neutral"
                            >
                              Reset
                            </button>
                          </div>
                        </div>

                        {/* Presets */}
                        <div className="pt-2 border-t border-zinc-800">
                          <div className="grid grid-cols-2 gap-1.5">
                            <button
                              onClick={() => {
                                const def = getScaledWatermark(selectedItem.width, selectedItem.height);
                                updateSelectedBox(def);
                              }}
                              className="py-1 px-2 rounded bg-zinc-800/80 hover:bg-zinc-700 text-zinc-300 border border-zinc-700/80 text-[11px] text-center"
                            >
                              Reset Corner
                            </button>
                            <button
                              onClick={() => {
                                const def = getScaledWatermark(selectedItem.width, selectedItem.height);
                                updateSelectedBox({
                                  x: Math.max(16, Math.round(selectedItem.width - def.x - def.width)),
                                  y: def.y,
                                  width: def.width,
                                  height: def.height,
                                });
                              }}
                              className="py-1 px-2 rounded bg-zinc-800/80 hover:bg-zinc-700 text-zinc-300 border border-zinc-700/80 text-[11px] text-center"
                            >
                              Bottom-Left
                            </button>
                          </div>
                        </div>

                        {/* Apply to All */}
                        <button
                          onClick={applyCoordinatesToAll}
                          className="w-full py-1.5 rounded-lg bg-zinc-800 hover:bg-zinc-700 text-zinc-300 border border-zinc-700 font-medium text-xs transition flex items-center justify-center gap-1.5"
                          title="Apply these coordinates to all images in the queue"
                        >
                          <CopyCheck className="w-3 h-3 text-zinc-400" />
                          Apply to all images
                        </button>
                      </div>
                    </div>
                  )}
                </div>
              )}

              {/* Card 2: Queue / File Manager */}
              <div className="bg-zinc-900/50 border border-zinc-800/80 rounded-2xl p-4 shadow-xl flex flex-col gap-3">
                <div className="flex items-center justify-between border-b border-zinc-800/80 pb-2.5">
                  <div className="flex items-center gap-2">
                    <span className="text-xs font-medium text-zinc-200">Queue ({items.length})</span>
                    {items.length > 1 && (
                      <div className="flex items-center bg-zinc-950 border border-zinc-800 rounded p-0.5">
                        <button
                          onClick={selectPrevImage}
                          className="p-0.5 text-zinc-400 hover:text-white rounded hover:bg-zinc-800 transition"
                          title="Previous image (Up arrow)"
                        >
                          <ChevronUp className="w-3.5 h-3.5" />
                        </button>
                        <button
                          onClick={selectNextImage}
                          className="p-0.5 text-zinc-400 hover:text-white rounded hover:bg-zinc-800 transition"
                          title="Next image (Down arrow)"
                        >
                          <ChevronDown className="w-3.5 h-3.5" />
                        </button>
                      </div>
                    )}
                    {isProcessing && (
                      <Loader2 className="w-3 h-3 animate-spin text-zinc-400" />
                    )}
                  </div>

                  <div className="flex items-center gap-2">
                    <button
                      onClick={() => {
                        if (fileInputRef.current) {
                          fileInputRef.current.value = "";
                          fileInputRef.current.click();
                        }
                      }}
                      className="px-2.5 py-1 rounded-md bg-zinc-800 hover:bg-zinc-700 text-zinc-200 text-xs font-medium flex items-center gap-1 transition"
                    >
                      <Upload className="w-3 h-3" />
                      Add
                    </button>
                    <button
                      onClick={clearAll}
                      disabled={isProcessing}
                      className="text-zinc-500 hover:text-red-400 text-xs transition"
                    >
                      Clear
                    </button>
                  </div>
                </div>

                {/* Scrollable list of images */}
                <div className="flex flex-col gap-1.5 max-h-[300px] overflow-y-auto pr-1">
                  {items.map((it) => (
                    <div
                      key={it.id}
                      onClick={() => setSelectedId(it.id)}
                      className={`p-2 rounded-xl border text-xs flex items-center justify-between gap-2.5 cursor-pointer transition ${
                        selectedId === it.id
                          ? "bg-zinc-800/90 border-zinc-500 shadow-sm text-white"
                          : "bg-zinc-950/40 border-zinc-800/80 hover:border-zinc-700 text-zinc-400 hover:text-zinc-200"
                      }`}
                    >
                      <div className="flex items-center gap-2.5 min-w-0">
                        {it.isVideo ? (
                          <div className="w-9 h-9 rounded bg-zinc-800 border border-zinc-700 shrink-0 flex items-center justify-center text-zinc-300">
                            <Video className="w-4 h-4 text-purple-400" />
                          </div>
                        ) : it.previewUrl || it.originalUrl ? (
                          <img
                            src={it.previewUrl || it.originalUrl}
                            alt=""
                            className="w-9 h-9 rounded object-cover bg-black border border-zinc-800 shrink-0"
                          />
                        ) : (
                          <div className="w-9 h-9 rounded bg-zinc-800 shrink-0" />
                        )}
                        <div className="flex flex-col min-w-0">
                          <span className="font-medium text-[11px] truncate max-w-[170px]" title={it.name}>
                            {it.name}
                          </span>
                          <span className="text-[10px] text-zinc-500 font-mono">
                            {it.width ? `${it.width}×${it.height}` : ""}
                          </span>
                        </div>
                      </div>

                      <div className="shrink-0 flex items-center gap-1.5">
                        {it.status === "done" && (
                          <CheckCircle2 className="w-3.5 h-3.5 text-emerald-400" />
                        )}
                        {it.status === "processing" && (
                          <Loader2 className="w-3.5 h-3.5 animate-spin text-zinc-400" />
                        )}

                        <button
                          onClick={(e) => removeItem(it.id, e)}
                          disabled={isProcessing && it.status === "processing"}
                          className="p-1 rounded-md text-zinc-500 hover:text-red-400 hover:bg-red-500/10 transition"
                          title="Remove from queue"
                        >
                          <X className="w-3.5 h-3.5" />
                        </button>
                      </div>
                    </div>
                  ))}
                </div>
              </div>
            </div>
          </div>
        )}
      </main>
    </div>
  );
}
