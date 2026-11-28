# Gemini Unmark ✦

> **100% Client-Side & Open-Source AI Watermark Remover for Google Gemini & Imagen Generated Images**

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Privacy: 100% In-Browser](https://img.shields.io/badge/Privacy-100%25%20In--Browser-brightgreen.svg)](#-100-client-side-privacy)
[![Tests: Passing](https://img.shields.io/badge/Tests-Passing-success.svg)](tests/)
[![Vite](https://img.shields.io/badge/Vite-Ready-646CFF.svg)](web/)
[![Python 3.9+](https://img.shields.io/badge/Python-3.9%2B-3776AB.svg)](pyproject.toml)

Batch-remove visible four-point sparkle watermarks from your Gemini and Imagen images with zero quality loss. Features a **modern 100% client-side React Web App** and a **high-precision Python CLI with neural LaMa AI inpainting**.

---

## 🌟 Highlights

- **🔒 100% In-Browser Privacy**: Your images never leave your computer. Everything runs locally in your browser memory via canvas diffusion — zero server uploads required.
- **🎯 Precise Shape-Based Astroid Masking**: Uses a 12-point mathematical astroid star polygon that matches the exact Gemini sparkle geometry. All surrounding background, lines, textures, and details outside the logo boundary remain **100% untouched bit-for-bit**.
- **⚡ Multiple Inpainting Engines**:
  - **In-Browser Engine**: Instant multi-pass directional diffusion canvas inpainting (~15ms per image).
  - **Local LaMa Neural Engine**: State-of-the-art Large Mask Inpainting (LaMa ONNX) with 512×512 context cropping for photorealistic texture reconstruction.
- **✨ Localized Dynamic Pixel Reveal Effect**: Visual indicator that pulses only over the watermark target box during processing, then smoothly depixelates to reveal the watermark-free image.
- **📐 Automatic Multi-Resolution Scaling**: Automatically detects and adapts watermark coordinates for standard sizes (1376×768), 2K (2752×1536), 4K (3840×2160), 1:1 square, or portrait crops.
- **🎛️ Interactive Visual Editor**:
  - Interactive Before/After split comparison slider.
  - 3.5× detail inspection corner magnifier.
  - Draggable & resizable watermark bounding box for custom watermark adjustments.
- **📦 Bulk Batch Processing & ZIP Export**: Drag-and-drop dozens or hundreds of images at once and download all cleaned images as a single zip archive.

---

## 🚀 Quick Start — Web App

### Run Locally

```bash
cd web
npm install
npm run dev
```

Open [http://localhost:5173](http://localhost:5173) in your browser.

### Deploy to GitHub Pages (One-Click)

This repository includes a preconfigured GitHub Actions workflow (`.github/workflows/deploy.yml`):
1. Fork or push this repository to GitHub.
2. In your repo: navigate to **Settings** > **Pages**.
3. Under **Build and deployment** > **Source**, select **GitHub Actions**.
4. Every push to `main` deploys the latest version automatically!

---

## 🐍 Python CLI & Neural LaMa AI

For headless batch processing, scripts, pipelines, and neural AI inpainting:

### Installation

```bash
# Clone the repository
git clone https://github.com/your-username/gemini-unmark.git
cd gemini-unmark

# Setup virtual environment
python -m venv .venv
source .venv/bin/activate   # On Windows: .\.venv\Scripts\Activate.ps1

# Install dependencies
pip install -e ".[dev]"
pip install -r requirements.txt
```

### CLI Usage

```bash
# Clean all images in a folder using LaMa AI:
python lama_unmark.py "path/to/images" -o "path/to/cleaned"

# Export as lossless PNG:
python lama_unmark.py "path/to/images" -o "path/to/cleaned_png" --format png

# Custom watermark coordinates (default: 1254 646 1304 696):
python lama_unmark.py "path/to/images" --box 1254 646 1304 696 -o "path/to/cleaned"
```

### Local API Server

Launch the optional lightweight FastAPI server to accelerate the Web UI with neural LaMa inpainting:

```bash
python server.py
# Server starts on http://localhost:8000 (detected automatically by web UI)
```

---

## 📁 Repository Structure

```text
gemini-unmark/
├── .github/workflows/deploy.yml   # GitHub Pages automated deployment
├── gemini_unmark/                 # Python core package
│   ├── templates/                 # Reference sparkle templates (48x48, dual sparkle)
│   ├── cli.py                     # Command-line interface
│   ├── core.py                    # Classical inpainting and star masking
│   ├── detector.py                # Multi-template detection engine
│   ├── lama.py                    # Neural LaMa ONNX inpainter
│   ├── restorer.py                # Alpha unblending engine
│   └── video.py                   # Video watermark temporal processor
├── tests/                         # Pytest test suite
├── web/                           # 100% Client-Side React Web App
│   ├── src/                       # TypeScript React source
│   │   ├── components/PixelReveal # Localized dynamic pixel animation component
│   │   ├── utils/inpainter.ts     # Client-side canvas inpainting & API client
│   │   └── App.tsx                # Main app layout, batch queue & editor
├── lama_unmark.py                 # Standalone LaMa runner
├── server.py                      # Optional local LaMa inpainting API server
├── pyproject.toml                 # Python package configuration
└── requirements.txt               # Python dependencies
```

---

## 🧪 Running Tests

```bash
# Python test suite
pytest

# Web app build & type check
cd web
npm run build
```

---

## 🤝 Contributing

Contributions are welcomed! Please see [CONTRIBUTING.md](CONTRIBUTING.md) for setup details, style guidelines, and open ideas.

---

## 📄 License

Distributed under the **MIT License**. See [LICENSE](LICENSE) for details.
