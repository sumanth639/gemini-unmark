<div align="center">

# ✦ Gemini Unmark

**Remove the visible Gemini sparkle watermark from images and videos, using local neural inpainting.**

[![License](https://img.shields.io/badge/License-MIT-blue.svg?style=flat-square)](LICENSE)
[![Python](https://img.shields.io/badge/Python-3.9%2B-3776ab.svg?style=flat-square)](#requirements)
[![LaMa](https://img.shields.io/badge/LaMa-ONNX-8b5cf6.svg?style=flat-square)](#how-it-works)
[![React](https://img.shields.io/badge/React-UI-61dafb.svg?style=flat-square)](web/)

[Choose a mode](#choose-how-to-use-it) ·
[Install](#step-1-install-shared) ·
[Option 1: Web](#option-1-web-interface) ·
[Option 2: CLI](#option-2-command-line-cli) ·
[How it works](#how-it-works) ·
[Limitations](#limitations)

</div>

---

Gemini Unmark detects the small sparkle logo that Gemini stamps in the bottom-right corner of generated images, masks only the logo shape, and reconstructs the pixels underneath with the [LaMa](https://github.com/advimman/lama) inpainting model. Everything runs on your machine. No images are uploaded anywhere.

## Choose how to use it

You can use Gemini Unmark in two ways. Both use the same neural engine.

| | **Option 1: Web interface** | **Option 2: Command line (CLI)** |
|---|---|---|
| Best for | A few images, visual checking, videos | Whole folders, scripts, automation |
| How you work | Drag and drop in the browser | Run a command in the terminal |
| Manual correction | Yes: draggable box, before/after slider, zoom lens | Yes: `--box` coordinates |
| Batch + ZIP download | Yes | Yes (writes to an output folder) |
| Video support | Yes (needs FFmpeg) | No |
| Needs Node.js | Yes, once, to build the UI | No |
| Jump to | [Option 1](#option-1-web-interface) | [Option 2](#option-2-command-line-cli) |

## Features

- **Neural inpainting:** LaMa (ONNX) rebuilds the covered area, matching the surrounding texture and lighting.
- **Interactive adjustable box:** draggable and 8-way resizable target box with pointer-lock precision, allowing you to manually reposition, resize, and fine-tune watermark coordinates anywhere on the image.
- **Shape-accurate mask:** a 12-point astroid star polygon follows the sparkle contour, so the edit stays confined to the logo and its immediate surroundings.
- **Automatic detection:** template matching finds the watermark across common resolutions (1376×768, 2K, 4K, square and custom crops), with a manual override.
- **Live web editor:** interactive before/after split comparison slider and 3.5× corner zoom inspection lens.
- **Batch processing:** clean many files at once and export results as an organized `.zip`.
- **Video support:** temporal watermark removal with the audio track preserved (web interface).

## Requirements

| Component | Needed for | Notes |
|---|---|---|
| Python 3.9+ | Both options | |
| Node.js 18+ | Option 1 only | Used once to build the web UI |
| FFmpeg | Video processing | Must be on your `PATH` |
| ~200 MB disk | LaMa model | Downloaded automatically on first run |

## Step 1: Install (shared)

Do this once, whichever option you choose.

```bash
git clone https://github.com/sumanth639/gemini-unmark.git
cd gemini-unmark

python -m venv .venv
source .venv/bin/activate        # Windows: .\.venv\Scripts\Activate.ps1

pip install -r requirements.txt
pip install -e .
```

The `lama.onnx` weights are downloaded from Hugging Face into `models/` the first time you run a LaMa job. After that, everything works offline.

---

## Option 1: Web interface

A browser-based editor served by a local FastAPI backend.

### Build the UI (first time only)

The server serves the compiled frontend from `web/dist/`, which is not committed to the repo, so build it once:

```bash
cd web
npm install
npm run build
cd ..
```

### Start the server

Make sure your virtual environment is active (or run directly with `.venv` Python):

```bash
# Windows (PowerShell):
.\.venv\Scripts\python.exe server.py

# macOS / Linux:
./.venv/bin/python server.py

# Or if your venv is already active:
python server.py
```

Then open <http://localhost:8000>.

### Using it

1. Drag and drop one or more images (or a video) into the page.
2. The watermark is detected automatically. If it is off, drag or resize the box manually.
3. Compare the result with the before/after slider and the 3.5× zoom lens.
4. Download a single file, or export everything as a `.zip`.

### Server options

```bash
python server.py --host 0.0.0.0 --port 9000
# or: PORT=9000 python server.py
```

### Frontend development

For hot reload, run the Python server and the Vite dev server side by side:

```bash
python server.py            # terminal 1
cd web && npm run dev       # terminal 2
```

Open <http://localhost:5173>. The dev server proxies API calls to the backend.

### API

The web UI talks to these endpoints, which you can also call directly. Interactive docs are at <http://localhost:8000/docs>.

| Endpoint | Method | Purpose |
|---|---|---|
| `/api/health` | GET | Server status and whether video support (FFmpeg) is available |
| `/api/detect` | POST | Locate the watermark in an uploaded image |
| `/api/inpaint` | POST | Remove the watermark from an uploaded image |
| `/api/video/inpaint` | POST | Remove the watermark from an uploaded video |

---

## Option 2: Command line (CLI)

No browser or Node.js needed. Ideal for folders of images and automation.

### Quick commands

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
|---|---|---|
| `-o, --output` | `cleaned` | Output folder |
| `-r, --recursive` | off | Process subfolders |
| `--format` | `keep` | `keep`, `jpg` or `png` |
| `--quality` | `95` | JPEG quality |
| `--grow` | `3` | Extra mask dilation in pixels |
| `--box X0 Y0 X1 Y1` | `1254 646 1304 700` | Watermark coordinates |
| `--suffix` | none | Appended to output filenames |
| `--overwrite` | off | Replace existing outputs |
| `--model` | auto | Path to a custom `lama.onnx` |

### The `gemini-unmark` command

The installed package also provides a more general CLI with automatic size and position detection and parallel workers:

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

Run `gemini-unmark clean --help` for all options (`--size`, `--margin`, `--grow`, `--workers`, `--suffix`, and so on).

---

## How it works

```text
 Input image
     │
     ├─► Detector ─► sparkle location ─► 12-point star mask
     │                                         │
     └─► LaMa ONNX (512×512 context patch) ◄───┘
                        │
                  Clean output
```

1. **Detect:** a normalized template match locates the sparkle, scaled to the image resolution. You can bypass this with a manual box.
2. **Mask:** a binary mask is built from the star geometry, slightly dilated to cover anti-aliased edges.
3. **Inpaint:** the masked context patch goes through LaMa, and the reconstructed region is blended back into the original image.

## Project structure

```text
gemini-unmark/
├── gemini_unmark/            # Core Python package
│   ├── templates/            # Reference sparkle templates
│   ├── cli.py                # `gemini-unmark` entry point
│   ├── core.py               # Options, polygon masks, classical inpainting
│   ├── detector.py           # Template-based watermark detection
│   ├── lama.py               # LaMa ONNX inpainter and model download
│   ├── restorer.py           # Alpha unblending
│   └── video.py              # Video processing via FFmpeg
├── web/                      # React + Vite + Tailwind frontend (Option 1)
│   └── src/
│       ├── components/       # PixelReveal animation
│       ├── utils/            # Inpainting helpers and server client
│       └── App.tsx           # Editor, batch queue, UI
├── models/                   # Auto-downloaded model weights (git-ignored)
├── lama_unmark.py            # Standalone batch script (Option 2)
├── server.py                 # FastAPI backend + static UI hosting (Option 1)
├── pyproject.toml
└── requirements.txt
```

## Limitations

- **Only the visible logo is removed.** Invisible watermarks such as SynthID are embedded across the whole image and are not affected by this tool.
- **Complex backgrounds can show artifacts.** Inpainting is a reconstruction, not a recovery of the original pixels. Busy textures or sharp edges behind the logo may look slightly off, so check the result.
- **Detection is tuned for Gemini's current logo style and placement.** If Google changes the sparkle's look or position, set the box manually.
- **Video is slower than images** because frames are processed individually.

## License and disclaimer

Released under the [MIT License](LICENSE).

This tool is intended for cleaning images and videos that you created or have the rights to edit. You are responsible for complying with Google's terms of service and any applicable laws, including requirements to disclose AI-generated content.

## Acknowledgements

- [LaMa: Resolution-robust Large Mask Inpainting with Fourier Convolutions](https://github.com/advimman/lama)
- [Carve/LaMa-ONNX](https://huggingface.co/Carve/LaMa-ONNX) for the ONNX export