# Gemini Unmark ✦

> **100% Client-Side & Open-Source AI Watermark Remover for Google Gemini & Imagen Images**

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Zero Uploads](https://img.shields.io/badge/Privacy-100%25%20In--Browser-brightgreen.svg)](#100-client-side-privacy)

Batch-remove visible four-point sparkle watermarks from your Gemini and Imagen images with zero quality loss. Features both a **modern 100% client-side React Web App** and a **high-precision Python CLI with LaMa AI inpainting**.

---

## 🌟 Highlights

- **100% Client-Side Web App**: Zero server uploads. Process hundreds of images directly in your browser with complete privacy.
- **Precise Shape-Based Masking**: Uses a 12-point astroid star polygon that fits the exact Gemini sparkle logo. Surrounding background, linework, and textures outside the watermark remain **100% untouched bit-for-bit**.
- **State-of-the-Art Inpainting**:
  - **In-Browser**: Fast multi-pass directional diffusion canvas inpainting (~15ms per image).
  - **Python CLI**: Powered by Large Mask Inpainting (LaMa ONNX) with 512×512 local context cropping.
- **2K / 4K Resolution Support**: Automatically scales watermark geometry proportionally for 1376×768, 2K (2752×1536), 4K (3840×2160), or custom aspect ratios.
- **Bulk Processing & ZIP Export**: Drag-and-drop 100+ images and export all cleaned results as a single ZIP with one click.
- **Interactive Before/After Slider**: Real-time split comparison with corner zoom to inspect fine pixel details.

---

## 🚀 Web App (100% In-Browser)

### Run Locally

```bash
cd web
npm install
npm run dev
```

Open [http://localhost:5173](http://localhost:5173) in your browser.

### Deploy to GitHub Pages for Free

1. Push this repository to GitHub.
2. In your GitHub repository:
   - Go to **Settings** > **Pages**.
   - Under **Build and deployment** > **Source**, select **GitHub Actions**.
3. Every time you push to `main`, GitHub Actions will build and deploy the app live automatically!

*(Also deployable to Vercel, Netlify, or Cloudflare Pages with zero configuration.)*

---

## 🐍 Python CLI & LaMa AI

For local command-line workflows and neural AI inpainting using LaMa:

### Setup

```bash
# Clone and enter the repository
git clone https://github.com/your-username/gemini-unmark.git
cd gemini-unmark

# Setup virtual environment
python -m venv .venv
source .venv/bin/activate   # Windows: .\.venv\Scripts\Activate.ps1

# Install dependencies
pip install -e .
pip install onnxruntime
```

### Usage

```powershell
# Clean all images in a folder using LaMa AI inpainting:
python lama_unmark.py "path/to/images" -o "path/to/cleaned"

# Export as lossless PNG:
python lama_unmark.py "path/to/images" -o "path/to/cleaned_png" --format png

# Custom watermark coordinates (default: 1254 646 1304 696):
python lama_unmark.py "path/to/images" --box 1254 646 1304 696 -o "path/to/cleaned"
```

---

## 📐 Watermark Geometry (1376×768 & 2K / 4K)

Default Gemini 1376×768 coordinates:
```javascript
const WATERMARK = {
  imageWidth: 1376,
  imageHeight: 768,
  x: 1254,
  y: 646,
  width: 50,
  height: 50
};
```
For 2K, 4K, or upscaled images, coordinates scale automatically.

---

## 🔒 100% Client-Side Privacy

All browser processing happens locally on your machine via HTML5 Canvas and memory Blobs. **No images, logs, or metadata are ever transmitted to any external server.**

---

## 📄 License

[MIT](LICENSE)
