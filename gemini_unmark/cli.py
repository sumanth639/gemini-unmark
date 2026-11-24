from __future__ import annotations

import argparse
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

from tqdm import tqdm

from .core import SUPPORTED_EXTS, Options, calibrate, process_file


def collect(inputs, recursive):
    items = []
    for raw in inputs:
        p = Path(raw)
        if p.is_dir():
            it = p.rglob("*") if recursive else p.glob("*")
            for f in sorted(it):
                if f.is_file() and f.suffix.lower() in SUPPORTED_EXTS:
                    items.append((f, f.relative_to(p)))
        elif p.is_file() and p.suffix.lower() in SUPPORTED_EXTS:
            items.append((p, Path(p.name)))
        else:
            print(f"skip (not found / unsupported): {p}", file=sys.stderr)
    return items


def _job(args):
    src, dst, opts = args
    try:
        process_file(src, dst, opts)
        return src, "ok", ""
    except Exception as e:  # keep the batch going
        return src, "error", str(e)


def cmd_clean(a):
    opts = Options(method=a.method, size=a.size, margin=a.margin,
                   alpha_map=a.alpha_map, radius=a.radius, grow=a.grow,
                   jpeg_quality=a.quality)
    if opts.method == "alpha" and not opts.alpha_map:
        print("error: --method alpha needs --alpha-map", file=sys.stderr)
        return 2

    out_dir = Path(a.output)
    jobs, skipped = [], 0
    for src, rel in collect(a.inputs, a.recursive):
        dst = out_dir / rel.with_name(rel.stem + a.suffix + rel.suffix)
        if dst.exists() and not a.overwrite:
            skipped += 1
            continue
        jobs.append((src, dst, opts))

    if not jobs:
        print(f"nothing to do ({skipped} skipped because output exists; use --overwrite)")
        return 0
    if a.dry_run:
        for src, dst, _ in jobs:
            print(f"{src} -> {dst}")
        return 0

    ok = err = 0
    with ProcessPoolExecutor(max_workers=a.workers) as ex:
        futs = [ex.submit(_job, j) for j in jobs]
        for f in tqdm(as_completed(futs), total=len(futs), unit="img"):
            src, status, msg = f.result()
            if status == "ok":
                ok += 1
            else:
                err += 1
                tqdm.write(f"error: {src}: {msg}")
    print(f"done: {ok} cleaned, {err} failed, {skipped} skipped -> {out_dir}")
    return 1 if err else 0


def cmd_calibrate(a):
    box = calibrate(Path(a.image), Path(a.output), a.size, a.margin)
    print(f"alpha map written to {a.output} (box {box})")
    return 0


def build_parser():
    p = argparse.ArgumentParser(prog="gemini-unmark",
                                description="Batch-remove the visible Gemini sparkle watermark.")
    sub = p.add_subparsers(dest="cmd", required=True)

    c = sub.add_parser("clean", help="clean files / folders")
    c.add_argument("inputs", nargs="+", help="image files and/or folders")
    c.add_argument("-o", "--output", default="cleaned", help="output folder (default: ./cleaned)")
    c.add_argument("-r", "--recursive", action="store_true", help="descend into sub-folders")
    c.add_argument("--method", choices=["lama", "inpaint", "alpha"], default="lama")
    c.add_argument("--alpha-map", help="alpha map PNG (for --method alpha)")
    c.add_argument("--size", type=int, help="sparkle box size in px (default: auto)")
    c.add_argument("--margin", type=int, help="offset from right/bottom edge in px (default: auto)")
    c.add_argument("--radius", type=int, default=3, help="inpaint radius (default 3)")
    c.add_argument("--grow", type=int, default=4, help="expand the mask by N px (default 4)")
    c.add_argument("--quality", type=int, default=95, help="JPEG/WebP quality (default 95)")
    c.add_argument("--suffix", default="", help="append to output filenames, e.g. _clean")
    c.add_argument("--overwrite", action="store_true", help="replace existing outputs")
    c.add_argument("-j", "--workers", type=int, default=None, help="parallel processes")
    c.add_argument("--dry-run", action="store_true", help="list what would be written")
    c.set_defaults(fn=cmd_clean)

    k = sub.add_parser("calibrate",
                       help="make an alpha map from a Gemini image with a flat black background")
    k.add_argument("image")
    k.add_argument("-o", "--output", default="alpha_map.png")
    k.add_argument("--size", type=int)
    k.add_argument("--margin", type=int)
    k.set_defaults(fn=cmd_calibrate)
    return p


def main(argv=None):
    a = build_parser().parse_args(argv)
    return a.fn(a)


if __name__ == "__main__":
    raise SystemExit(main())
