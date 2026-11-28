<div align="center">

# ✦ Gemini Unmark

**Remove the visible Gemini sparkle watermark from images and videos, using local neural inpainting.**

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg?style=flat-square)](LICENSE)
[![Python 3.9+](https://img.shields.io/badge/Python-3.9%2B-3776AB.svg?style=flat-square)](#requirements)
[![Inpainting: LaMa](https://img.shields.io/badge/Inpainting-LaMa%20ONNX-8b5cf6.svg?style=flat-square)](#how-it-works)
[![Frontend: React](https://img.shields.io/badge/Frontend-React-61dafb.svg?style=flat-square)](web/)

<br />

[Features](#features) • [Quick start](#quick-start) • [CLI usage](#cli-usage) • [How it works](#how-it-works) • [API](#api) • [Project structure](#project-structure) • [Limitations](#limitations)

</div>

---

Gemini Unmark detects the small sparkle logo that Gemini stamps in the bottom-right corner of generated images, masks only the logo shape, and reconstructs the pixels underneath with the [LaMa](https://github.com/advimman/lama) inpainting model. Everything runs on your machine. No images are uploaded anywhere.

---

## Features

- **Neural inpainting.** Both the web app and the CLI use LaMa (ONNX) to rebuild the covered area, matching the surrounding texture and lighting.
- **Shape-accurate mask.** A 12-point astroid star polygon follows the sparkle contour, so the edit stays confined to the logo and its immediate surroundings rather than a big rectangle.
- **Automatic detection.** Template matching finds the watermark across common resolutions (1376×768, 2K, 4K, square and custom crops). You can override it with a manual box.
- **Web editor.** Before/after slider, 3.5× zoom lens, and a draggable, resizable watermark box for manual correction.
- **Batch processing.** Drop in many files and download the results as a single `.zip`.
- **Video support.** Temporal watermark removal for Gemini video clips, with the audio track preserved (requires FFmpeg).
- **Multiple methods in the CLI.** `lama` (default), `inpaint` (OpenCV, no model needed) and `alpha` (calibrated alpha-blend reversal).

---

## Requirements

| Component | Needed for | Notes |
| :--- | :--- | :--- |
| **Python 3.9+** | Everything | Core runtime |
| **Node.js 18+** | Building the web UI | Not needed for CLI-only use |
| **FFmpeg** | Video processing | Must be on your `PATH` |
| **~200 MB disk** | LaMa model | Downloaded automatically on first run into `models/` |

---

## Quick start

### 1. Install

```bash
git clone https://github.com/sumanth639/gemini-unmark.git
cd gemini-unmark
python -m venv .venv
source .venv/bin/activate    # Windows: .\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
pip install -e .
```

The `lama.onnx` weights are fetched from Hugging Face into `models/` the first time you run a LaMa job. After that, everything works offline.

### 2. Build the web UI

The server serves the compiled frontend from `web/dist/`, so build it once:

```bash
cd web
npm install
npm run build
cd ..
```

### 3. Run

```bash
python server.py
```

Open [http://localhost:8000](http://localhost:8000).

**Server options:**

```bash
python server.py --host 0.0.0.0 --port 9000
# or via environment:
PORT=9000 python server.py
```

For frontend development with hot reload, run `npm run dev` inside `web/` and open [http://localhost:5173](http://localhost:5173). The Vite dev server proxies API calls to the Python backend, so keep `python server.py` running too.

---

## CLI usage

### Batch LaMa script

`lama_unmark.py` is the simplest way to clean a folder:

```bash
# Clean every image in a folder
python lama_unmark.py "path/to/images" -o "path/to/cleaned"

# Export as lossless PNG
python lama_unmark.py "path/to/images" -o cleaned --format png

# Custom watermark box (X0 Y0 X1 Y1)
python lama_unmark.py "path/to/images" --box 1254 646 1304 696 -o cleaned

# Recurse into subfolders and add a filename suffix
python lama_unmark.py "path/to/images" -r --suffix _clean -o cleaned
```

The default box, `1254 646 1304 700`, matches 1376×768 Gemini images.

| Flag | Default | Description |
| :--- | :--- | :--- |
| `-o, --output` | `cleaned` | Output folder |
| `-r, --recursive` | off | Process subfolders |
| `--format` | `keep` | `keep`, `jpg` or `png` |
| `--quality` | `95` | JPEG quality |
| `--grow` | `3` | Extra mask dilation in pixels |
| `--box X0 Y0 X1 Y1` | `1254 646 1304 700` | Watermark coordinates |
| `--suffix` | none | Appended to output filenames |
| `--overwrite` | off | Replace existing outputs |
| `--model` | auto | Path to a custom `lama.onnx` |

### `gemini-unmark` command

The installed package exposes a more general CLI with automatic size/position detection and parallel workers:

```bash
# Clean files or folders (LaMa by default)
gemini-unmark clean image.png other_folder/ -o cleaned

# Use OpenCV inpainting instead (no model download)
gemini-unmark clean images/ --method inpaint

# Preview what would be written
gemini-unmark clean images/ --dry-run

# Build an alpha map from an image with a flat black background,
# then use it for near-exact alpha-blend reversal
gemini-unmark calibrate black_bg_sample.png -o alpha_map.png
gemini-unmark clean images/ --method alpha --alpha-map alpha_map.png
```

Run `gemini-unmark clean --help` for the full option list (`--size`, `--margin`, `--grow`, `--workers`, `--suffix`, and so on).

---

## How it works

```text
Input image
    │
    ├─► Detector ──► sparkle location ──► 12-point star mask
    │                                             │
    └─► LaMa ONNX (512×512 context patch) ◄───────┘
                      │
                 Clean output
```

1. **Detect.** A normalized template match locates the sparkle, scaled to the image resolution. You can bypass this with a manual box.
2. **Mask.** A binary mask is built from the star geometry, slightly dilated to cover anti-aliased edges.
3. **Inpaint.** The masked context patch is passed through LaMa, and the reconstructed region is blended back into the original image.

---

## API

The FastAPI server exposes the endpoints the web UI uses, which you can also call directly:

| Endpoint | Method | Purpose |
| :--- | :--- | :--- |
| `/api/health` | GET | Server status and whether video support (FFmpeg) is available |
| `/api/detect` | POST | Locate the watermark in an uploaded image |
| `/api/inpaint` | POST | Remove the watermark from an uploaded image |
| `/api/video/inpaint` | POST | Remove the watermark from an uploaded video |

Interactive docs are available at [http://localhost:8000/docs](http://localhost:8000/docs) while the server is running.

---

## Project structure

```text
gemini-unmark/
├── gemini_unmark/         # Core Python package
│   ├── templates/         # Reference sparkle templates
│   ├── cli.py             # `gemini-unmark` entry point
│   ├── core.py            # Options, polygon masks, classical inpainting
│   ├── detector.py        # Template-based watermark detection
│   ├── lama.py            # LaMa ONNX inpainter and model download
│   ├── restorer.py        # Alpha unblending
│   └── video.py           # Video processing via FFmpeg
├── web/                   # React + Vite + Tailwind frontend
│   └── src/
│       ├── components/    # PixelReveal animation
│       ├── utils/         # Inpainting helpers and server client
│       └── App.tsx        # Editor, batch queue, UI
├── models/                # Auto-downloaded model weights (git-ignored)
├── lama_unmark.py         # Standalone batch script
├── server.py              # FastAPI backend + static UI hosting
├── pyproject.toml
└── requirements.txt
```

---

## Limitations

- **Only the visible logo is removed.** Invisible watermarks such as SynthID are embedded across the whole image and are not affected by this tool.
- **Complex backgrounds can show artifacts.** Inpainting is a reconstruction, not a recovery of the original pixels. Busy textures or sharp edges behind the logo may look slightly off. Use the manual box and zoom lens to check the result.
- **Detection is tuned for Gemini's current logo style and placement.** If Google changes the sparkle's look or position, detection may fail and you will need to set the box manually.
- **Video is slower than images** because frames are processed individually.

---

## License and disclaimer

Released under the [MIT License](LICENSE).

This tool is intended for cleaning images and videos that you created or have the rights to edit. You are responsible for complying with Google's terms of service and any applicable laws, including requirements to disclose AI-generated content.

---

## Acknowledgements

- [LaMa: Resolution-robust Large Mask Inpainting with Fourier Convolutions](https://github.com/advimman/lama)
- [Carve/LaMa-ONNX](https://huggingface.co/Carve/LaMa-ONNX) for the ONNX export
