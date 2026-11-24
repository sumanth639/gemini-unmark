import numpy as np
from PIL import Image

from gemini_unmark import Options, process_file, watermark_box
from gemini_unmark.core import star_mask


def make_marked(path, w=800, h=800, alpha_strength=0.5):
    """Smooth gradient image + synthetic white sparkle composited at the expected spot."""
    xs, ys = np.meshgrid(np.linspace(40, 200, w), np.linspace(60, 160, h))
    base = np.stack([xs, ys, (xs + ys) / 2], axis=-1).astype(np.uint8)
    x0, y0, x1, y1 = watermark_box(w, h)
    a = (star_mask(x1 - x0, grow=0) / 255.0 * alpha_strength).astype(np.float32)
    marked = base.copy().astype(np.float32)
    region = marked[y0:y1, x0:x1]
    marked[y0:y1, x0:x1] = region * (1 - a[..., None]) + 255 * a[..., None]
    Image.fromarray(marked.astype(np.uint8)).save(path)
    return base, a


def region_err(a, b, box):
    x0, y0, x1, y1 = box
    return np.abs(a[y0:y1, x0:x1].astype(int) - b[y0:y1, x0:x1].astype(int)).mean()


def test_inpaint_reduces_error(tmp_path):
    src = tmp_path / "m.png"
    base, _ = make_marked(src)
    dst = tmp_path / "out" / "m.png"
    process_file(src, dst, Options(method="inpaint"))
    box = watermark_box(800, 800)
    before = region_err(np.array(Image.open(src).convert("RGB")), base, box)
    after = region_err(np.array(Image.open(dst).convert("RGB")), base, box)
    assert after < before / 3


def test_alpha_restores_almost_exactly(tmp_path):
    import cv2
    src = tmp_path / "m.png"
    base, a = make_marked(src)
    amap = tmp_path / "alpha.png"
    cv2.imwrite(str(amap), (a * 255).astype(np.uint8))
    dst = tmp_path / "out.png"
    process_file(src, dst, Options(method="alpha", alpha_map=str(amap)))
    box = watermark_box(800, 800)
    after = region_err(np.array(Image.open(dst).convert("RGB")), base, box)
    assert after < 1.5


def test_small_image_rejected(tmp_path):
    p = tmp_path / "tiny.png"
    Image.new("RGB", (40, 40)).save(p)
    try:
        process_file(p, tmp_path / "o.png", Options())
    except ValueError:
        return
    raise AssertionError("expected ValueError")
