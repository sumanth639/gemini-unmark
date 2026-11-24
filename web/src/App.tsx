import React, { useState, useRef, useCallback } from "react";
import {
  Upload,
  Download,
  Trash2,
  Sparkles,
  ShieldCheck,
  Settings,
  Sliders,
  CheckCircle2,
  Eye,
  Loader2,
  Maximize2,
  FileArchive,
  RefreshCw,
  Code2,
} from "lucide-react";
import JSZip from "jszip";
import { saveAs } from "file-saver";
import {
  processImageFile,
  type WatermarkConfig,
  DEFAULT_PRESET,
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
  error?: string;
}

export function App() {
  const [items, setItems] = useState<ProcessedItem[]>([]);
  const [selectedId, setSelectedId] = useState<string | null>(null);
  const [isProcessing, setIsProcessing] = useState(false);
  const [exportFormat, setExportFormat] = useState<"keep" | "jpg" | "png">("keep");
  const [quality, setQuality] = useState(0.95);
  const [autoScale, setAutoScale] = useState(true);
  const [customBox, setCustomBox] = useState<WatermarkConfig>({
    x: DEFAULT_PRESET.x,
    y: DEFAULT_PRESET.y,
    width: DEFAULT_PRESET.width,
    height: DEFAULT_PRESET.height,
    grow: DEFAULT_PRESET.grow,
  });
  const [showSettings, setShowSettings] = useState(false);
  const [splitPos, setSplitPos] = useState(50);
  const [zoomCorner, setZoomCorner] = useState(false);

  const fileInputRef = useRef<HTMLInputElement>(null);

  // Handle file addition
  const handleFiles = useCallback((files: FileList | File[]) => {
    const validFiles = Array.from(files).filter((f) =>
      /\.(png|jpe?g|webp|bmp)$/i.test(f.name)
    );
    if (!validFiles.length) return;

    const newItems: ProcessedItem[] = validFiles.map((file) => ({
      id: `${file.name}-${file.lastModified}-${Math.random()}`,
      file,
      name: file.name,
      size: file.size,
      width: 0,
      height: 0,
      status: "pending",
    }));

    setItems((prev) => [...prev, ...newItems]);
    if (!selectedId && newItems.length > 0) {
      setSelectedId(newItems[0].id);
    }
  }, [selectedId]);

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
        const box = autoScale ? undefined : customBox;
        const result = await processImageFile(item.file, box, exportFormat, quality);

        setItems((prev) =>
          prev.map((it) =>
            it.id === item.id
              ? {
                  ...it,
                  status: "done",
                  width: result.width,
                  height: result.height,
                  originalUrl: result.originalUrl,
                  previewUrl: result.previewUrl,
                  blob: result.blob,
                  durationMs: result.durationMs,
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

  const selectedItem = items.find((it) => it.id === selectedId) || items[0];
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
                100% Client-Side
              </span>
            </h1>
            <p className="text-xs text-gray-400 hidden sm:block">
              Precise shape-based AI watermark removal for Google Gemini & Imagen images
            </p>
          </div>
        </div>

        <div className="flex items-center gap-2 sm:gap-3">
          <div className="flex items-center gap-1.5 text-xs text-emerald-400 bg-emerald-500/10 border border-emerald-500/20 px-3 py-1.5 rounded-lg">
            <ShieldCheck className="w-4 h-4" />
            <span className="hidden md:inline">Zero Server Uploads • Private & In-Browser</span>
          </div>

          <button
            onClick={() => setShowSettings(!showSettings)}
            className={`p-2 rounded-lg border transition ${
              showSettings
                ? "bg-indigo-600 text-white border-indigo-500"
                : "bg-gray-800/60 text-gray-300 border-gray-700 hover:bg-gray-700"
            }`}
            title="Settings"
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
        {/* Settings Panel Drawer */}
        {showSettings && (
          <div className="bg-[#121826] border border-gray-800 rounded-2xl p-5 shadow-xl flex flex-col gap-4 animate-in fade-in slide-in-from-top-2 duration-200">
            <div className="flex items-center justify-between border-b border-gray-800 pb-3">
              <div className="flex items-center gap-2 text-sm font-semibold text-gray-200">
                <Sliders className="w-4 h-4 text-indigo-400" />
                Watermark & Export Configuration
              </div>
              <button
                onClick={() => {
                  setAutoScale(true);
                  setCustomBox({
                    x: DEFAULT_PRESET.x,
                    y: DEFAULT_PRESET.y,
                    width: DEFAULT_PRESET.width,
                    height: DEFAULT_PRESET.height,
                    grow: DEFAULT_PRESET.grow,
                  });
                }}
                className="text-xs text-indigo-400 hover:text-indigo-300"
              >
                Reset to 1376×768 Defaults
              </button>
            </div>

            <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-4 text-xs">
              <div>
                <label className="block text-gray-400 mb-1">Resolution Scaling</label>
                <div className="flex gap-2">
                  <button
                    onClick={() => setAutoScale(true)}
                    className={`flex-1 py-1.5 px-3 rounded-lg border text-center transition ${
                      autoScale
                        ? "bg-indigo-600/30 border-indigo-500 text-indigo-300"
                        : "bg-gray-800/40 border-gray-700 text-gray-400 hover:bg-gray-800"
                    }`}
                  >
                    Auto (1K / 2K / 4K)
                  </button>
                  <button
                    onClick={() => setAutoScale(false)}
                    className={`flex-1 py-1.5 px-3 rounded-lg border text-center transition ${
                      !autoScale
                        ? "bg-indigo-600/30 border-indigo-500 text-indigo-300"
                        : "bg-gray-800/40 border-gray-700 text-gray-400 hover:bg-gray-800"
                    }`}
                  >
                    Fixed Coordinates
                  </button>
                </div>
              </div>

              <div>
                <label className="block text-gray-400 mb-1">
                  Export Format {exportFormat === "jpg" && `(${Math.round(quality * 100)}%)`}
                </label>
                <div className="flex gap-2">
                  <select
                    value={exportFormat}
                    onChange={(e) => setExportFormat(e.target.value as any)}
                    className="flex-1 bg-gray-900 border border-gray-700 rounded-lg px-2.5 py-1.5 text-gray-200 focus:outline-none focus:border-indigo-500"
                  >
                    <option value="keep">Original</option>
                    <option value="png">PNG</option>
                    <option value="jpg">JPG</option>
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
                <label className="block text-gray-400 mb-1">
                  Watermark Box (X: {customBox.x}, Y: {customBox.y})
                </label>
                <div className="flex gap-2">
                  <input
                    type="number"
                    disabled={autoScale}
                    value={customBox.x}
                    onChange={(e) =>
                      setCustomBox((p) => ({ ...p, x: parseInt(e.target.value) || 0 }))
                    }
                    className="w-1/2 bg-gray-900 border border-gray-700 rounded-lg px-2 py-1.5 text-gray-200 disabled:opacity-40"
                    placeholder="X"
                  />
                  <input
                    type="number"
                    disabled={autoScale}
                    value={customBox.y}
                    onChange={(e) =>
                      setCustomBox((p) => ({ ...p, y: parseInt(e.target.value) || 0 }))
                    }
                    className="w-1/2 bg-gray-900 border border-gray-700 rounded-lg px-2 py-1.5 text-gray-200 disabled:opacity-40"
                    placeholder="Y"
                  />
                </div>
              </div>

              <div>
                <label className="block text-gray-400 mb-1">
                  Size (W: {customBox.width}px, H: {customBox.height}px)
                </label>
                <div className="flex gap-2">
                  <input
                    type="number"
                    disabled={autoScale}
                    value={customBox.width}
                    onChange={(e) =>
                      setCustomBox((p) => ({ ...p, width: parseInt(e.target.value) || 50 }))
                    }
                    className="w-1/2 bg-gray-900 border border-gray-700 rounded-lg px-2 py-1.5 text-gray-200 disabled:opacity-40"
                    placeholder="Width"
                  />
                  <input
                    type="number"
                    disabled={autoScale}
                    value={customBox.height}
                    onChange={(e) =>
                      setCustomBox((p) => ({ ...p, height: parseInt(e.target.value) || 50 }))
                    }
                    className="w-1/2 bg-gray-900 border border-gray-700 rounded-lg px-2 py-1.5 text-gray-200 disabled:opacity-40"
                    placeholder="Height"
                  />
                </div>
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
                  className={`px-4 py-2 rounded-xl text-xs font-semibold flex items-center gap-2 shadow-lg transition ${
                    isProcessing
                      ? "bg-indigo-600/50 text-indigo-200 cursor-not-allowed"
                      : totalDone === items.length
                      ? "bg-gray-800 text-gray-400 cursor-default"
                      : "bg-indigo-600 hover:bg-indigo-500 text-white shadow-indigo-600/25"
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
                      All Cleaned
                    </>
                  ) : (
                    <>
                      <RefreshCw className="w-3.5 h-3.5" />
                      Clean All Images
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

            {/* Preview Section */}
            {selectedItem && (
              <div className="bg-[#121826] border border-gray-800 rounded-3xl p-5 shadow-2xl flex flex-col gap-4">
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
                        Cleaned in {selectedItem.durationMs}ms
                      </span>
                    )}
                  </div>

                  <div className="flex items-center gap-2 text-xs">
                    <button
                      onClick={() => setZoomCorner(!zoomCorner)}
                      className={`px-3 py-1.5 rounded-lg border flex items-center gap-1.5 transition ${
                        zoomCorner
                          ? "bg-indigo-600/30 border-indigo-500 text-indigo-300"
                          : "bg-gray-800/60 border-gray-700 text-gray-400 hover:bg-gray-800"
                      }`}
                    >
                      <Maximize2 className="w-3.5 h-3.5" />
                      {zoomCorner ? "Full View" : "Zoom Watermark"}
                    </button>
                    {selectedItem.blob && (
                      <button
                        onClick={() => saveAs(selectedItem.blob!, `clean_${selectedItem.name}`)}
                        className="px-3 py-1.5 rounded-lg bg-indigo-600 hover:bg-indigo-500 text-white flex items-center gap-1.5 font-medium transition shadow-md shadow-indigo-600/20"
                      >
                        <Download className="w-3.5 h-3.5" />
                        Download
                      </button>
                    )}
                  </div>
                </div>

                {/* Split Before / After Viewer */}
                <div className="relative w-full h-[460px] bg-black/60 rounded-2xl overflow-hidden select-none border border-gray-800/80 flex items-center justify-center">
                  {selectedItem.previewUrl ? (
                    <div className="relative w-full h-full flex items-center justify-center overflow-hidden">
                      {/* Before (Original) Image */}
                      <img
                        src={selectedItem.originalUrl}
                        alt="Original"
                        className={`absolute max-w-full max-h-full object-contain pointer-events-none transition-transform duration-200 ${
                          zoomCorner ? "scale-[3.5] origin-bottom-right" : ""
                        }`}
                      />

                      {/* After (Cleaned) Image with clip-path */}
                      <div
                        className="absolute inset-0 flex items-center justify-center pointer-events-none overflow-hidden"
                        style={{ clipPath: `inset(0 0 0 ${splitPos}%)` }}
                      >
                        <img
                          src={selectedItem.previewUrl}
                          alt="Cleaned"
                          className={`max-w-full max-h-full object-contain transition-transform duration-200 ${
                            zoomCorner ? "scale-[3.5] origin-bottom-right" : ""
                          }`}
                        />
                      </div>

                      {/* Split Divider Handle */}
                      <div
                        className="absolute top-0 bottom-0 w-0.5 bg-white shadow-[0_0_10px_rgba(255,255,255,0.7)] cursor-ew-resize z-20 flex items-center justify-center"
                        style={{ left: `${splitPos}%` }}
                      >
                        <div className="w-6 h-6 rounded-full bg-white text-gray-900 shadow-xl flex items-center justify-center text-[10px] font-bold">
                          ↔
                        </div>
                      </div>

                      {/* Interactive Drag Overlay */}
                      <input
                        type="range"
                        min="0"
                        max="100"
                        value={splitPos}
                        onChange={(e) => setSplitPos(Number(e.target.value))}
                        className="absolute inset-0 w-full h-full opacity-0 cursor-ew-resize z-30"
                      />

                      {/* Badges */}
                      <span className="absolute top-3 left-3 bg-black/70 backdrop-blur text-gray-300 text-[11px] px-2.5 py-1 rounded-md font-mono border border-white/10 z-10 pointer-events-none">
                        Before (Original)
                      </span>
                      <span className="absolute top-3 right-3 bg-indigo-600/80 backdrop-blur text-white text-[11px] px-2.5 py-1 rounded-md font-mono border border-indigo-400/20 z-10 pointer-events-none">
                        After (Cleaned)
                      </span>
                    </div>
                  ) : (
                    <div className="flex flex-col items-center justify-center gap-3 text-gray-400">
                      <Eye className="w-8 h-8 opacity-40" />
                      <p className="text-xs">
                        Click "Clean All Images" to inpaint and view the comparison.
                      </p>
                    </div>
                  )}
                </div>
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
