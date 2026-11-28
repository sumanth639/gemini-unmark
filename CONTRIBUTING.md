# Contributing to Gemini Unmark

Thank you for your interest in contributing to Gemini Unmark! Whether you are reporting a bug, improving the documentation, optimizing the inpainting algorithms, or enhancing the web UI, your help is welcome.

---

## 🛠️ Development Setup

### 1. Web Application (React + TypeScript + Tailwind CSS + Vite)

The frontend is a 100% client-side web application running purely in the browser.

```bash
cd web
npm install
npm run dev
```

To build and check types:
```bash
npm run build
```

### 2. Python Package & CLI (`gemini-unmark`)

The Python backend provides both classical diffusion inpainting, automated sparkle detection, and neural LaMa ONNX inpainting.

```bash
# Create and activate virtual environment
python -m venv .venv
source .venv/bin/activate  # On Windows: .\.venv\Scripts\Activate.ps1

# Install package in editable mode with development dependencies
pip install -e ".[dev]"
pip install -r requirements.txt

# Run test suite
pytest
```

---

## 📋 Contribution Guidelines

1. **Keep Client-Side Privacy Intact**: The web application must remain fully functional client-side without mandating remote cloud servers or third-party tracking.
2. **Precision First**: Inpainting must preserve surrounding pixels outside the detected watermark mask 100% bit-for-bit.
3. **Format & Quality**: Ensure `npm run build` in `web/` and `pytest` in the Python root pass cleanly before opening a pull request.
4. **Clean Commits**: Write clear, descriptive commit messages following standard conventional commit guidelines (e.g. `feat: ...`, `fix: ...`, `docs: ...`).

---

## 💡 Ideas to Work On

- [ ] WebAssembly / WebGPU ONNX runtime in-browser for zero-server neural LaMa inference.
- [ ] Additional automated template detectors for subtle or non-standard aspect ratios.
- [ ] Improved batch export options (custom file naming templates, sidecar metadata).
- [ ] Additional localized video inpainting performance optimizations.

---

## 📄 License

By contributing to Gemini Unmark, you agree that your contributions will be licensed under the project's [MIT License](LICENSE).
