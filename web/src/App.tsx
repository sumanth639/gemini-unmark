import React, { useState, useRef, useCallback, useEffect } from "react";
import {
  Upload,
  Download,
  Trash2,
  Sparkles,
  ShieldCheck,
  Settings,
  Sliders,
  CheckCircle2,
  Loader2,
  Maximize2,
  FileArchive,
  RefreshCw,
  Code2,
  Crosshair,
  ArrowRightLeft,
  CopyCheck,
  Cpu,
} from "lucide-react";
import JSZip from "jszip";
import { saveAs } from "file-saver";
import {
  processImageFile,
  type WatermarkConfig,
  DEFAULT_PRESET,
  getScaledWatermark,
  checkLocalLamaServer,
  getApiBaseUrl,
  setApiBaseUrl,
} from "./utils/inpainter";

interface ProcessedItem {
  id: string;
  file: File;
  name: string;
  size: number;
  width: number;
  height: number;
  status: "pending" | "processing" | "done" | "error";
  originalUrl?: string;
  previewUrl?: string;
  blob?: Blob;
  durationMs?: number;
  engine?: "LaMa Neural AI" | "In-Browser Client";
  error?: string;
  box: WatermarkConfig;
}

export function App() {
  const [items, setItems] = useState<ProcessedItem[]>([]);
  const [selectedId, setSelectedId] = useState<string | null>(null);
  const [isProcessing, setIsProcessing] = useState(false);
  const [exportFormat, setExportFormat] = useState<"keep" | "jpg" | "png">("keep");
  const [quality, setQuality] = useState(0.95);
  const [showSettings, setShowSettings] = useState(false);
  const [splitPos, setSplitPos] = useState(50);
  const [zoomCorner, setZoomCorner] = useState(false);
  const [editorMode, setEditorMode] = useState<"preview" | "adjust">("preview");
  const [workMode, setWorkMode] = useState<"auto" | "advanced">("auto");
  const [showTargetBox, setShowTargetBox] = useState(false);
  const [lamaServerAvailable, setLamaServerAvailable] = useState<boolean>(true);
  const [engineMode, setEngineMode] = useState<"auto" | "lama" | "client">("auto");
  const [customApiUrl, setCustomApiUrl] = useState<string>(() => getApiBaseUrl());

  const fileInputRef = useRef<HTMLInputElement>(null);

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

  // Handle file addition: purely add to list and select first, wait until user clicks Start!
  const handleFiles = useCallback(
    async (files: FileList | File[]) => {
      const validFiles = Array.from(files).filter((f) =>
        /\.(png|jpe?g|webp|bmp)$/i.test(f.name)
      );
      if (!validFiles.length) return;

      const newItems: ProcessedItem[] = [];

      for (const file of validFiles) {
        const dims = await getImageDimensions(file);
        const autoBox = getScaledWatermark(dims.width, dims.height);

        newItems.push({
          id: `${file.name}-${file.lastModified}-${Math.random().toString(36).slice(2, 7)}`,
          file,
          name: file.name,
          size: file.size,
          width: dims.width,
          height: dims.height,
          status: "pending",
          box: autoBox,
          originalUrl: URL.createObjectURL(file),
        });
      }

      setItems((prev) => [...prev, ...newItems]);
      if (!selectedId && newItems.length > 0) {
        setSelectedId(newItems[0].id);
      }
    },
    [selectedId]
  );

  // Drag and drop handlers
  const onDrop = useCallback(
    (e: React.DragEvent) => {
      e.preventDefault();
      if (e.dataTransfer.files) {
        handleFiles(e.dataTransfer.files);
      }
    },
    [handleFiles]
  );

  // Re-process a specific item with its custom box
  const processSingleItem = async (itemId: string, customBox?: WatermarkConfig) => {
    const item = items.find((it) => it.id === itemId);
    if (!item) return;

    setItems((prev) =>
      prev.map((it) => (it.id === itemId ? { ...it, status: "processing" } : it))
    );

    try {
      const boxToUse = customBox || item.box;
      const result = await processImageFile(
        item.file,
        boxToUse,
        exportFormat,
        quality,
        engineMode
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
    setIsProcessing(true);

    const pending = items.filter((it) => it.status === "pending" || it.status === "error");

    for (const item of pending) {
      setItems((prev) =>
        prev.map((it) => (it.id === item.id ? { ...it, status: "processing" } : it))
      );

      try {
        const result = await processImageFile(
          item.file,
          item.box,
          exportFormat,
          quality,
          engineMode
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

  // Update box parameter for current selected item
  const updateSelectedBox = (updates: Partial<WatermarkConfig>) => {
    if (!selectedItem) return;
    const newBox = { ...selectedItem.box, ...updates };

    setItems((prev) =>
      prev.map((it) => (it.id === selectedItem.id ? { ...it, box: newBox } : it))
    );
  };

  const totalDone = items.filter((it) => it.status === "done").length;
  const progressPercent = items.length > 0 ? Math.round((totalDone / items.length) * 100) : 0;

  return (
    <div className="min-h-screen bg-[#0b0f17] text-gray-100 flex flex-col font-sans">
      {/* Top Header */}
      <header className="border-b border-gray-800/80 bg-[#0d131f]/90 backdrop-blur sticky top-0 z-30 px-6 py-3.5 flex items-center justify-between">
        <div className="flex items-center gap-3">
          <div className="w-9 h-9 rounded-xl bg-gradient-to-br from-indigo-500 to-purple-600 flex items-center justify-center shadow-lg shadow-indigo-500/20">
            <Sparkles className="w-5 h-5 text-white" />
          </div>
          <div>
            <h1 className="text-lg font-semibold tracking-tight text-white flex items-center gap-2">
              Gemini Unmark
              <span className="text-[11px] font-normal uppercase tracking-wider px-2 py-0.5 rounded-full bg-indigo-500/10 text-indigo-400 border border-indigo-500/20">
                {lamaServerAvailable ? "LaMa AI Powered" : "100% Client-Side"}
              </span>
            </h1>
            <p className="text-xs text-gray-400 hidden sm:block">
              {lamaServerAvailable
                ? "Powered by LaMa Neural AI for indistinguishable, zero-blur watermark removal"
                : "Precise shape-based AI watermark removal for Google Gemini & Imagen images"}
            </p>
          </div>
        </div>

        <div className="flex items-center gap-2 sm:gap-3">
          {lamaServerAvailable ? (
            <div className="flex items-center gap-1.5 text-xs text-emerald-400 bg-emerald-500/10 border border-emerald-500/25 px-3 py-1.5 rounded-lg shadow-sm shadow-emerald-500/10">
              <Cpu className="w-4 h-4 text-emerald-400 animate-pulse" />
              <span className="font-semibold hidden md:inline">LaMa Neural AI Active (Zero-Blur Native Quality)</span>
              <span className="font-semibold md:hidden">LaMa AI Active</span>
            </div>
          ) : (
            <div
              className="flex items-center gap-1.5 text-xs text-amber-300 bg-amber-500/10 border border-amber-500/20 px-3 py-1.5 rounded-lg"
              title="Run 'python server.py' to activate the 100% LaMa AI Neural Engine"
            >
              <ShieldCheck className="w-4 h-4 text-amber-400" />
              <span className="hidden md:inline">In-Browser Fallback (Run 'python server.py' for LaMa AI)</span>
              <span className="md:hidden">Client Mode</span>
            </div>
          )}

          <button
            onClick={() => setShowSettings(!showSettings)}
            className={`p-2 rounded-lg border transition ${
              showSettings
                ? "bg-indigo-600 text-white border-indigo-500"
                : "bg-gray-800/60 text-gray-300 border-gray-700 hover:bg-gray-700"
            }`}
            title="Global Settings"
          >
            <Settings className="w-4 h-4" />
          </button>

          <a
            href="https://github.com"
            target="_blank"
            rel="noreferrer"
            className="flex items-center gap-1.5 text-xs bg-gray-800 hover:bg-gray-700 border border-gray-700 px-3 py-1.5 rounded-lg text-gray-200 transition"
          >
            <Code2 className="w-4 h-4" />
            <span className="hidden sm:inline">Source Code</span>
          </a>
        </div>
      </header>

      {/* Main Container */}
      <main className="flex-1 max-w-7xl w-full mx-auto p-4 sm:p-6 flex flex-col gap-6">
        {/* Global Export Settings Drawer */}
        {showSettings && (
          <div className="bg-[#121826] border border-gray-800 rounded-2xl p-5 shadow-xl flex flex-col gap-4 animate-in fade-in slide-in-from-top-2 duration-200">
            <div className="flex items-center justify-between border-b border-gray-800 pb-3">
              <div className="flex items-center gap-2 text-sm font-semibold text-gray-200">
                <Sliders className="w-4 h-4 text-indigo-400" />
                Global Engine & Export Configuration
              </div>
            </div>

            <div className="grid grid-cols-1 sm:grid-cols-3 gap-4 text-xs">
              <div>
                <label className="block text-gray-400 mb-1">Inpainting AI Engine</label>
                <select
                  value={engineMode}
                  onChange={(e) => setEngineMode(e.target.value as any)}
                  className="w-full bg-gray-900 border border-gray-700 rounded-lg px-2.5 py-1.5 text-gray-200 focus:outline-none focus:border-indigo-500"
                >
                  <option value="auto">
                    Auto ({lamaServerAvailable ? "LaMa AI Neural Server" : "In-Browser Client"})
                  </option>
                  <option value="lama" disabled={!lamaServerAvailable}>
                    LaMa Neural AI (Local Server: Zero Blur)
                  </option>
                  <option value="client">In-Browser Client (Offline Fallback)</option>
                </select>
                <span className="text-[10px] text-gray-500 mt-1 block">
                  {lamaServerAvailable
                    ? "✓ Connected to native Python LaMa ONNX engine"
                    : "Tip: Run 'python server.py' to activate native LaMa ONNX quality"}
                </span>
              </div>

              <div>
                <label className="block text-gray-400 mb-1">
                  Export Format {exportFormat === "jpg" && `(${Math.round(quality * 100)}% Quality)`}
                </label>
                <div className="flex gap-2">
                  <select
                    value={exportFormat}
                    onChange={(e) => setExportFormat(e.target.value as any)}
                    className="flex-1 bg-gray-900 border border-gray-700 rounded-lg px-2.5 py-1.5 text-gray-200 focus:outline-none focus:border-indigo-500"
                  >
                    <option value="keep">Same as Original</option>
                    <option value="png">Lossless PNG</option>
                    <option value="jpg">High Quality JPG</option>
                  </select>
                  {exportFormat === "jpg" && (
                    <input
                      type="number"
                      min="50"
                      max="100"
                      value={Math.round(quality * 100)}
                      onChange={(e) => setQuality((parseInt(e.target.value) || 95) / 100)}
                      className="w-16 bg-gray-900 border border-gray-700 rounded-lg px-2 py-1.5 text-gray-200"
                      title="JPEG Quality"
                    />
                  )}
                </div>
              </div>

              <div>
                <label className="block text-gray-400 mb-1">Default 1376×768 Watermark Preset</label>
                <div className="text-gray-400 bg-gray-900/80 border border-gray-800 px-3 py-1.5 rounded-lg font-mono text-[11px]">
                  X: {DEFAULT_PRESET.x}, Y: {DEFAULT_PRESET.y}, Size: {DEFAULT_PRESET.width}×
                  {DEFAULT_PRESET.height}px
                </div>
              </div>
            </div>

            {/* Custom Backend URL (For Hugging Face Spaces / Cloud or local) */}
            <div className="pt-3 border-t border-gray-800 flex flex-wrap items-center justify-between gap-3 text-xs">
              <div className="flex-1 min-w-[280px]">
                <label className="block text-gray-400 mb-1">
                  LaMa Neural AI Backend Endpoint (Local or Cloud URL)
                </label>
                <div className="flex items-center gap-2">
                  <input
                    type="text"
                    value={customApiUrl}
                    onChange={(e) => {
                      setCustomApiUrl(e.target.value);
                      setApiBaseUrl(e.target.value);
                    }}
                    placeholder="http://127.0.0.1:8000 or https://your-space.hf.space"
                    className="flex-1 bg-gray-900 border border-gray-700 rounded-lg px-2.5 py-1.5 text-gray-200 font-mono text-[11px] focus:outline-none focus:border-indigo-500"
                  />
                  <button
                    onClick={async () => {
                      const res = await checkLocalLamaServer(customApiUrl);
                      setLamaServerAvailable(res.available);
                    }}
                    className="px-3 py-1.5 rounded-lg bg-gray-800 hover:bg-gray-700 text-gray-300 border border-gray-700 text-xs font-medium"
                  >
                    Test Connection
                  </button>
                </div>
              </div>
              <div className="text-[11px] text-gray-400">
                Status:{" "}
                {lamaServerAvailable ? (
                  <span className="text-emerald-400 font-semibold">● Connected (LaMa AI Active)</span>
                ) : (
                  <span className="text-amber-400 font-medium">○ Offline (Using Client Fallback)</span>
                )}
              </div>
            </div>
          </div>
        )}

        {/* Dropzone Area */}
        {items.length === 0 ? (
          <div
            onDragOver={(e) => e.preventDefault()}
            onDrop={onDrop}
            onClick={() => fileInputRef.current?.click()}
            className="border-2 border-dashed border-gray-700 hover:border-indigo-500 rounded-3xl p-12 text-center bg-[#121826]/40 hover:bg-[#121826]/80 cursor-pointer transition flex flex-col items-center justify-center gap-4 my-auto min-h-[360px]"
          >
            <div className="w-16 h-16 rounded-2xl bg-indigo-500/10 border border-indigo-500/20 flex items-center justify-center text-indigo-400 shadow-xl shadow-indigo-500/10">
              <Upload className="w-8 h-8" />
            </div>
            <div>
              <h2 className="text-xl font-semibold text-white">
                Drag and drop your Gemini images here
              </h2>
              <p className="text-sm text-gray-400 mt-1 max-w-md mx-auto">
                Batch processing supported. Upload 1 or 100+ images at once. Supports PNG, JPG,
                WebP up to 4K resolutions.
              </p>
            </div>
            <button className="mt-2 px-5 py-2.5 rounded-xl bg-indigo-600 hover:bg-indigo-500 text-white font-medium text-sm transition shadow-lg shadow-indigo-600/20">
              Select Images from Computer
            </button>
            <input
              ref={fileInputRef}
              type="file"
              multiple
              accept="image/*"
              className="hidden"
              onChange={(e) => e.target.files && handleFiles(e.target.files)}
            />
          </div>
        ) : (
          <div className="flex flex-col gap-6">
            {/* Action Bar */}
            <div className="bg-[#121826] border border-gray-800 rounded-2xl p-4 flex flex-wrap items-center justify-between gap-4">
              <div className="flex items-center gap-4">
                <button
                  onClick={() => fileInputRef.current?.click()}
                  className="px-3.5 py-2 rounded-xl bg-gray-800 hover:bg-gray-700 text-gray-200 border border-gray-700 text-xs font-medium flex items-center gap-2 transition"
                >
                  <Upload className="w-4 h-4" />
                  Add More Images
                </button>
                <input
                  ref={fileInputRef}
                  type="file"
                  multiple
                  accept="image/*"
                  className="hidden"
                  onChange={(e) => e.target.files && handleFiles(e.target.files)}
                />

                <div className="text-xs text-gray-400">
                  <span className="text-white font-semibold">{items.length}</span> images loaded (
                  <span className="text-emerald-400 font-medium">{totalDone}</span> cleaned)
                </div>
              </div>

              <div className="flex items-center gap-2 sm:gap-3">
                <button
                  onClick={clearAll}
                  disabled={isProcessing}
                  className="px-3 py-2 rounded-xl text-gray-400 hover:text-red-400 hover:bg-red-500/10 text-xs font-medium transition flex items-center gap-1.5"
                >
                  <Trash2 className="w-3.5 h-3.5" />
                  Clear All
                </button>

                <button
                  onClick={processAll}
                  disabled={isProcessing || totalDone === items.length}
                  className={`px-5 py-2.5 rounded-xl text-xs font-bold flex items-center gap-2 shadow-lg transition ${
                    isProcessing
                      ? "bg-indigo-600/50 text-indigo-200 cursor-not-allowed"
                      : totalDone === items.length
                      ? "bg-gray-800 text-gray-400 cursor-default"
                      : "bg-gradient-to-r from-indigo-500 to-purple-600 hover:from-indigo-400 hover:to-purple-500 text-white shadow-indigo-500/25 scale-100 hover:scale-[1.02] active:scale-[0.98]"
                  }`}
                >
                  {isProcessing ? (
                    <>
                      <Loader2 className="w-4 h-4 animate-spin" />
                      Processing ({progressPercent}%)
                    </>
                  ) : totalDone === items.length ? (
                    <>
                      <CheckCircle2 className="w-4 h-4 text-emerald-400" />
                      All Images Cleaned
                    </>
                  ) : (
                    <>
                      <Sparkles className="w-4 h-4 text-amber-300" />
                      Start Cleaning Images ({items.length - totalDone} ready)
                    </>
                  )}
                </button>

                {totalDone > 0 && (
                  <button
                    onClick={downloadAllZip}
                    className="px-4 py-2 rounded-xl bg-emerald-600 hover:bg-emerald-500 text-white text-xs font-semibold flex items-center gap-2 shadow-lg shadow-emerald-600/20 transition"
                  >
                    <FileArchive className="w-3.5 h-3.5" />
                    Download ZIP ({totalDone})
                  </button>
                )}
              </div>
            </div>

            {/* Mode Switcher: Auto Mode (Default) vs Advanced Mode */}
            <div className="flex items-center justify-between flex-wrap gap-3 bg-[#121826]/70 border border-gray-800/80 p-2 rounded-2xl">
              <div className="flex items-center gap-1.5 bg-gray-950/80 p-1 rounded-xl border border-gray-800">
                <button
                  onClick={() => {
                    setWorkMode("auto");
                    setEditorMode("preview");
                  }}
                  className={`px-4 py-2 rounded-lg text-xs font-semibold flex items-center gap-2 transition ${
                    workMode === "auto"
                      ? "bg-indigo-600 text-white shadow-lg shadow-indigo-600/20"
                      : "text-gray-400 hover:text-gray-200"
                  }`}
                >
                  <Sparkles className="w-3.5 h-3.5 text-indigo-200" />
                  Auto Mode (Default)
                </button>
                <button
                  onClick={() => setWorkMode("advanced")}
                  className={`px-4 py-2 rounded-lg text-xs font-semibold flex items-center gap-2 transition ${
                    workMode === "advanced"
                      ? "bg-indigo-600 text-white shadow-lg shadow-indigo-600/20"
                      : "text-gray-400 hover:text-gray-200"
                  }`}
                >
                  <Sliders className="w-3.5 h-3.5 text-indigo-300" />
                  Advanced Mode
                </button>
              </div>

              <div className="text-xs text-gray-400 flex items-center gap-2 px-2">
                {workMode === "auto" ? (
                  <span className="flex items-center gap-1.5 text-indigo-300 bg-indigo-500/10 px-3 py-1 rounded-lg border border-indigo-500/20">
                    <Sparkles className="w-3.5 h-3.5 text-indigo-400" />
                    Auto-scaled watermark geometry for 1K / 2K / 4K
                  </span>
                ) : (
                  <span className="flex items-center gap-1.5 text-amber-300 bg-amber-500/10 px-3 py-1 rounded-lg border border-amber-500/20">
                    <Sliders className="w-3.5 h-3.5 text-amber-400" />
                    Per-image custom controls (X, Y, Size, Strength, Grow)
                  </span>
                )}
              </div>
            </div>

            {/* Custom Editor & Preview Section */}
            {selectedItem && (
              <div className={workMode === "advanced" ? "grid grid-cols-1 lg:grid-cols-3 gap-6" : "w-full"}>
                {/* Interactive Canvas & Viewer */}
                <div className={`${workMode === "advanced" ? "lg:col-span-2" : "w-full"} bg-[#121826] border border-gray-800 rounded-3xl p-5 shadow-2xl flex flex-col gap-4`}>
                  <div className="flex items-center justify-between border-b border-gray-800 pb-3">
                    <div className="flex items-center gap-3">
                      <span className="text-sm font-semibold text-white truncate max-w-xs sm:max-w-md">
                        {selectedItem.name}
                      </span>
                      {selectedItem.width > 0 && (
                        <span className="text-[11px] font-mono bg-gray-800 px-2 py-0.5 rounded text-gray-300">
                          {selectedItem.width}×{selectedItem.height}
                        </span>
                      )}
                      {selectedItem.durationMs && (
                        <span className="text-[11px] text-emerald-400 bg-emerald-500/10 px-2 py-0.5 rounded border border-emerald-500/20">
                          {selectedItem.durationMs}ms
                        </span>
                      )}
                      {selectedItem.engine && (
                        <span
                          className={`text-[11px] font-semibold px-2 py-0.5 rounded border flex items-center gap-1 ${
                            selectedItem.engine === "LaMa Neural AI"
                              ? "text-emerald-400 bg-emerald-500/10 border-emerald-500/25"
                              : "text-amber-300 bg-amber-500/10 border-amber-500/25"
                          }`}
                        >
                          <Cpu className="w-3 h-3" />
                          {selectedItem.engine}
                        </span>
                      )}
                    </div>

                    {/* Mode Toggles in Advanced Mode */}
                    {workMode === "advanced" ? (
                      <div className="flex items-center gap-1.5 bg-gray-900/90 p-1 rounded-xl border border-gray-800">
                        <button
                          onClick={() => setEditorMode("preview")}
                          className={`px-3 py-1 rounded-lg text-xs font-medium transition flex items-center gap-1.5 ${
                            editorMode === "preview"
                              ? "bg-indigo-600 text-white shadow"
                              : "text-gray-400 hover:text-gray-200"
                          }`}
                        >
                          <ArrowRightLeft className="w-3.5 h-3.5" />
                          Before / After
                        </button>
                        <button
                          onClick={() => setEditorMode("adjust")}
                          className={`px-3 py-1 rounded-lg text-xs font-medium transition flex items-center gap-1.5 ${
                            editorMode === "adjust"
                              ? "bg-indigo-600 text-white shadow"
                              : "text-gray-400 hover:text-gray-200"
                          }`}
                        >
                          <Crosshair className="w-3.5 h-3.5" />
                          Target Overlay
                        </button>
                      </div>
                    ) : (
                      <span className="text-[11px] text-gray-500 hidden sm:inline">
                        Split Before / After View
                      </span>
                    )}
                  </div>

                  {/* Viewer / Interactive Editor Area */}
                  <div className="relative w-full h-[480px] bg-black/90 rounded-2xl overflow-hidden select-none border border-gray-800/80 flex items-center justify-center p-3">
                    {/* Inner Image Frame: sizes directly with the image */}
                    <div
                      className={`relative inline-block max-w-full max-h-full transition-transform duration-200 ${
                        zoomCorner ? "scale-[3.5] origin-bottom-right" : ""
                      }`}
                      onClick={(e) => {
                        if (editorMode !== "adjust") return;
                        const rect = e.currentTarget.getBoundingClientRect();
                        if (rect.width <= 0 || rect.height <= 0) return;
                        const clickX = (e.clientX - rect.left) / rect.width;
                        const clickY = (e.clientY - rect.top) / rect.height;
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
                        updateSelectedBox({ x: newX, y: newY });
                      }}
                    >
                      {/* Base Original Image */}
                      <img
                        src={selectedItem.originalUrl}
                        alt="Original"
                        className="max-h-[440px] max-w-full w-auto h-auto block select-none pointer-events-none rounded-sm shadow-2xl"
                      />

                      {/* Cleaned Image Overlay with Split Slider */}
                      {selectedItem.previewUrl && (
                        <div
                          className="absolute inset-0 overflow-hidden pointer-events-none select-none"
                          style={{
                            clipPath:
                              editorMode === "preview"
                                ? `inset(0 0 0 ${splitPos}%)`
                                : "none",
                            opacity: editorMode === "preview" ? 1 : 0,
                          }}
                        >
                          <img
                            src={selectedItem.previewUrl}
                            alt="Cleaned"
                            className="w-full h-full object-fill block select-none pointer-events-none rounded-sm"
                          />
                        </div>
                      )}

                      {/* Split Divider Handle (Only active and visible in Before/After preview mode when cleaned preview exists) */}
                      {editorMode === "preview" && selectedItem.previewUrl && (
                        <>
                          <div
                            className="absolute top-0 bottom-0 w-0.5 bg-white shadow-[0_0_12px_rgba(255,255,255,0.95)] z-20 flex items-center justify-center pointer-events-none"
                            style={{ left: `${splitPos}%` }}
                          >
                            <div className="w-6 h-6 rounded-full bg-white text-gray-900 shadow-xl flex items-center justify-center text-[9px] font-bold">
                              ↔
                            </div>
                          </div>

                          {/* Range Slider for Split */}
                          <input
                            type="range"
                            min="0"
                            max="100"
                            value={splitPos}
                            onChange={(e) => setSplitPos(Number(e.target.value))}
                            className="absolute inset-0 w-full h-full opacity-0 cursor-ew-resize z-30"
                            title="Drag to compare Before (Original) and After (Cleaned)"
                          />
                        </>
                      )}

                      {/* Target Box Indicator: Shown when in Target Overlay mode (Adjust) OR if user toggled showTargetBox */}
                      {(editorMode === "adjust" || showTargetBox) &&
                        selectedItem.width > 0 &&
                        selectedItem.height > 0 && (
                          <div
                            className="absolute pointer-events-none border-2 border-red-500 bg-red-500/20 shadow-[0_0_12px_rgba(239,68,68,0.6)]"
                            style={{
                              left: `${(selectedItem.box.x / selectedItem.width) * 100}%`,
                              top: `${(selectedItem.box.y / selectedItem.height) * 100}%`,
                              width: `${(selectedItem.box.width / selectedItem.width) * 100}%`,
                              height: `${(selectedItem.box.height / selectedItem.height) * 100}%`,
                            }}
                          >
                            <div className="absolute -top-5 left-0 bg-red-600 text-white text-[9px] px-1.5 py-0.5 rounded font-mono shadow whitespace-nowrap">
                              Watermark: {selectedItem.box.width}×{selectedItem.box.height}
                            </div>
                          </div>
                        )}

                      {/* Loading Overlay when processing */}
                      {selectedItem.status === "processing" && (
                        <div className="absolute inset-0 bg-black/60 backdrop-blur-xs flex flex-col items-center justify-center gap-2 z-40 text-white rounded-sm">
                          <Loader2 className="w-8 h-8 animate-spin text-indigo-400" />
                          <span className="text-xs font-medium">Removing Watermark...</span>
                        </div>
                      )}
                    </div>

                    {/* Badges on viewer */}
                    {editorMode === "preview" && selectedItem.previewUrl && (
                      <>
                        <span className="absolute top-3 left-3 bg-black/75 backdrop-blur text-gray-300 text-[11px] px-2.5 py-1 rounded-md font-mono border border-white/10 z-10 pointer-events-none">
                          Before (Original)
                        </span>
                        <span className="absolute top-3 right-3 bg-indigo-600/80 backdrop-blur text-white text-[11px] px-2.5 py-1 rounded-md font-mono border border-indigo-400/20 z-10 pointer-events-none">
                          After (Cleaned)
                        </span>
                      </>
                    )}

                    {editorMode === "adjust" && (
                      <span className="absolute top-3 left-3 bg-black/75 backdrop-blur text-red-300 text-[11px] px-2.5 py-1 rounded-md font-mono border border-red-500/30 z-10 pointer-events-none">
                        Target Overlay Mode (Click on image or use controls to reposition)
                      </span>
                    )}
                  </div>

                  {/* Viewer Toolbar */}
                  <div className="flex items-center justify-between text-xs pt-1 flex-wrap gap-2">
                    <div className="flex items-center gap-2">
                      <button
                        onClick={() => setZoomCorner(!zoomCorner)}
                        className={`px-3 py-1.5 rounded-lg border flex items-center gap-1.5 transition ${
                          zoomCorner
                            ? "bg-indigo-600/30 border-indigo-500 text-indigo-300"
                            : "bg-gray-800/60 border-gray-700 text-gray-400 hover:bg-gray-800"
                        }`}
                      >
                        <Maximize2 className="w-3.5 h-3.5" />
                        {zoomCorner ? "Full View" : "3.5× Watermark Zoom"}
                      </button>

                      <button
                        onClick={() => setShowTargetBox(!showTargetBox)}
                        className={`px-3 py-1.5 rounded-lg border flex items-center gap-1.5 transition ${
                          showTargetBox
                            ? "bg-red-500/20 border-red-500/50 text-red-300"
                            : "bg-gray-800/60 border-gray-700 text-gray-400 hover:bg-gray-800"
                        }`}
                        title="Toggle visible watermark bounding box overlay"
                      >
                        <Crosshair className="w-3.5 h-3.5" />
                        {showTargetBox ? "Hide Target Box" : "Show Target Box"}
                      </button>
                    </div>

                    <div className="flex items-center gap-2">
                      {selectedItem.status === "pending" && (
                        <button
                          onClick={() => processSingleItem(selectedItem.id)}
                          disabled={isProcessing}
                          className="px-4 py-1.5 rounded-lg bg-indigo-600 hover:bg-indigo-500 text-white flex items-center gap-1.5 font-semibold transition shadow-md shadow-indigo-600/25"
                        >
                          <Sparkles className="w-3.5 h-3.5" />
                          Clean This Image
                        </button>
                      )}

                      {selectedItem.blob && (
                        <button
                          onClick={() => saveAs(selectedItem.blob!, `clean_${selectedItem.name}`)}
                          className="px-3.5 py-1.5 rounded-lg bg-indigo-600 hover:bg-indigo-500 text-white flex items-center gap-1.5 font-medium transition shadow-md shadow-indigo-600/20"
                        >
                          <Download className="w-3.5 h-3.5" />
                          Download Cleaned Image
                        </button>
                      )}
                    </div>
                  </div>
                </div>

                {/* Right Col: Custom Editor Controls Panel for Selected Image (Only in Advanced Mode) */}
                {workMode === "advanced" && (
                  <div className="bg-[#121826] border border-gray-800 rounded-3xl p-5 shadow-2xl flex flex-col gap-4">
                    <div className="flex items-center justify-between border-b border-gray-800 pb-3">
                      <div className="flex items-center gap-2 text-sm font-semibold text-white">
                        <Sliders className="w-4 h-4 text-indigo-400" />
                        Custom Image Editor
                      </div>
                      <span className="text-[11px] text-gray-500 font-mono">
                        {selectedItem.width}×{selectedItem.height}
                      </span>
                    </div>

                    <div className="flex flex-col gap-4 text-xs">
                      {/* X Position */}
                      <div>
                        <div className="flex justify-between text-gray-400 mb-1">
                          <span>X Position (Horizontal)</span>
                          <span className="font-mono text-gray-200">{selectedItem.box.x} px</span>
                        </div>
                        <div className="flex items-center gap-2">
                          <input
                            type="range"
                            min="0"
                            max={Math.max(100, selectedItem.width - selectedItem.box.width)}
                            value={selectedItem.box.x}
                            onChange={(e) => updateSelectedBox({ x: Number(e.target.value) })}
                            className="flex-1 accent-indigo-500"
                          />
                          <input
                            type="number"
                            value={selectedItem.box.x}
                            onChange={(e) =>
                              updateSelectedBox({ x: parseInt(e.target.value) || 0 })
                            }
                            className="w-16 bg-gray-900 border border-gray-700 rounded-lg px-2 py-1 text-right text-gray-200 font-mono"
                          />
                        </div>
                      </div>

                      {/* Y Position */}
                      <div>
                        <div className="flex justify-between text-gray-400 mb-1">
                          <span>Y Position (Vertical)</span>
                          <span className="font-mono text-gray-200">{selectedItem.box.y} px</span>
                        </div>
                        <div className="flex items-center gap-2">
                          <input
                            type="range"
                            min="0"
                            max={Math.max(100, selectedItem.height - selectedItem.box.height)}
                            value={selectedItem.box.y}
                            onChange={(e) => updateSelectedBox({ y: Number(e.target.value) })}
                            className="flex-1 accent-indigo-500"
                          />
                          <input
                            type="number"
                            value={selectedItem.box.y}
                            onChange={(e) =>
                              updateSelectedBox({ y: parseInt(e.target.value) || 0 })
                            }
                            className="w-16 bg-gray-900 border border-gray-700 rounded-lg px-2 py-1 text-right text-gray-200 font-mono"
                          />
                        </div>
                      </div>

                      {/* Size (Width & Height) */}
                      <div>
                        <div className="flex justify-between text-gray-400 mb-1">
                          <span>Watermark Size</span>
                          <span className="font-mono text-gray-200">
                            {selectedItem.box.width} × {selectedItem.box.height} px
                          </span>
                        </div>
                        <div className="flex items-center gap-2">
                          <input
                            type="range"
                            min="16"
                            max="200"
                            value={selectedItem.box.width}
                            onChange={(e) => {
                              const val = Number(e.target.value);
                              updateSelectedBox({ width: val, height: val });
                            }}
                            className="flex-1 accent-indigo-500"
                          />
                          <input
                            type="number"
                            value={selectedItem.box.width}
                            onChange={(e) => {
                              const val = parseInt(e.target.value) || 50;
                              updateSelectedBox({ width: val, height: val });
                            }}
                            className="w-16 bg-gray-900 border border-gray-700 rounded-lg px-2 py-1 text-right text-gray-200 font-mono"
                          />
                        </div>
                      </div>

                      {/* Inpainting Strength */}
                      <div>
                        <div className="flex justify-between text-gray-400 mb-1">
                          <span>Inpainting Strength (Passes)</span>
                          <span className="font-mono text-indigo-400 font-medium">
                            {selectedItem.box.strength || 5} / 10
                          </span>
                        </div>
                        <div className="flex items-center gap-2">
                          <input
                            type="range"
                            min="1"
                            max="10"
                            value={selectedItem.box.strength || 5}
                            onChange={(e) =>
                              updateSelectedBox({ strength: Number(e.target.value) })
                            }
                            className="flex-1 accent-indigo-500"
                          />
                          <span className="text-[10px] text-gray-500 w-16 text-right">
                            {(selectedItem.box.strength || 5) > 6 ? "Deep" : "Local"}
                          </span>
                        </div>
                      </div>

                      {/* Mask Grow (Padding) */}
                      <div>
                        <div className="flex justify-between text-gray-400 mb-1">
                          <span>Mask Expansion (Padding)</span>
                          <span className="font-mono text-gray-200">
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
                            className="flex-1 accent-indigo-500"
                          />
                          <span className="text-[10px] text-gray-500 w-16 text-right">
                            {selectedItem.box.grow} px
                          </span>
                        </div>
                      </div>

                      {/* Quick Alignment Presets */}
                      <div className="pt-2 border-t border-gray-800">
                        <span className="block text-gray-400 mb-1.5 text-[11px]">
                          Quick Position Presets
                        </span>
                        <div className="grid grid-cols-2 gap-2">
                          <button
                            onClick={() => {
                              const def = getScaledWatermark(selectedItem.width, selectedItem.height);
                              updateSelectedBox(def);
                            }}
                            className="py-1 px-2 rounded-lg bg-gray-800/80 hover:bg-gray-700 text-gray-300 border border-gray-700/80 text-[11px] text-center"
                          >
                            Auto Bottom-Right
                          </button>
                          <button
                            onClick={() => {
                              updateSelectedBox({
                                x: 32,
                                y: selectedItem.height - selectedItem.box.height - 32,
                              });
                            }}
                            className="py-1 px-2 rounded-lg bg-gray-800/80 hover:bg-gray-700 text-gray-300 border border-gray-700/80 text-[11px] text-center"
                          >
                            Bottom-Left Corner
                          </button>
                        </div>
                      </div>

                      {/* Action Buttons for this Image */}
                      <div className="flex flex-col gap-2 pt-2 border-t border-gray-800">
                        <button
                          onClick={() => processSingleItem(selectedItem.id)}
                          className="w-full py-2.5 rounded-xl bg-indigo-600 hover:bg-indigo-500 text-white font-semibold text-xs transition shadow-lg shadow-indigo-600/20 flex items-center justify-center gap-2"
                        >
                          <RefreshCw className="w-3.5 h-3.5" />
                          Re-process This Image
                        </button>

                        <button
                          onClick={applyCoordinatesToAll}
                          className="w-full py-2 rounded-xl bg-gray-800 hover:bg-gray-700 text-gray-200 border border-gray-700 font-medium text-xs transition flex items-center justify-center gap-2"
                          title="Copy these coordinates to all images in the queue"
                        >
                          <CopyCheck className="w-3.5 h-3.5 text-indigo-400" />
                          Apply Settings to All Images
                        </button>
                      </div>
                    </div>
                  </div>
                )}
              </div>
            )}

            {/* Batch Grid / File Queue */}
            <div className="bg-[#121826] border border-gray-800 rounded-3xl p-5 shadow-xl flex flex-col gap-4">
              <h3 className="text-sm font-semibold text-gray-200 flex items-center justify-between">
                <span>Batch Queue ({items.length} items)</span>
                {isProcessing && (
                  <span className="text-xs font-normal text-indigo-400 flex items-center gap-1.5">
                    <Loader2 className="w-3.5 h-3.5 animate-spin" /> Processing queue...
                  </span>
                )}
              </h3>

              <div className="grid grid-cols-1 sm:grid-cols-2 md:grid-cols-3 lg:grid-cols-4 gap-3 max-h-[360px] overflow-y-auto pr-1">
                {items.map((it) => (
                  <div
                    key={it.id}
                    onClick={() => setSelectedId(it.id)}
                    className={`p-3 rounded-2xl border text-xs flex flex-col gap-2 cursor-pointer transition ${
                      selectedId === it.id
                        ? "bg-indigo-950/40 border-indigo-500 shadow-md shadow-indigo-500/10"
                        : "bg-gray-900/60 border-gray-800/80 hover:bg-gray-850 hover:border-gray-700"
                    }`}
                  >
                    <div className="flex items-center justify-between gap-2">
                      <span className="font-medium text-gray-200 truncate" title={it.name}>
                        {it.name}
                      </span>
                      {it.status === "done" && (
                        <CheckCircle2 className="w-4 h-4 text-emerald-400 shrink-0" />
                      )}
                      {it.status === "processing" && (
                        <Loader2 className="w-4 h-4 text-indigo-400 animate-spin shrink-0" />
                      )}
                      {it.status === "pending" && (
                        <span className="text-[10px] text-gray-500">Queued</span>
                      )}
                    </div>

                    <div className="flex items-center justify-between text-[11px] text-gray-400">
                      <span>{(it.size / (1024 * 1024)).toFixed(2)} MB</span>
                      {it.width > 0 && (
                        <span className="font-mono text-gray-500">
                          {it.width}×{it.height}
                        </span>
                      )}
                      {it.durationMs && (
                        <span className="text-emerald-400 font-mono">{it.durationMs}ms</span>
                      )}
                    </div>

                    {/* Coordinates tag */}
                    <div className="text-[10px] text-gray-500 font-mono truncate">
                      Box: ({it.box.x}, {it.box.y}) • {it.box.width}px
                    </div>
                  </div>
                ))}
              </div>
            </div>
          </div>
        )}
      </main>

      {/* Footer */}
      <footer className="border-t border-gray-800/80 py-4 px-6 text-center text-xs text-gray-500 flex flex-wrap items-center justify-between gap-2">
        <div>
          MIT Licensed • Open-Source Watermark Remover for Gemini / Imagen outputs.
        </div>
        <div className="flex items-center gap-4 text-gray-400">
          <span>100% Client-Side Inpainting</span>
          <span>•</span>
          <span>Fast Canvas Multi-Pass Telea Algorithm</span>
        </div>
      </footer>
    </div>
  );
}

export default App;
