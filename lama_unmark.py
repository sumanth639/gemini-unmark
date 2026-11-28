#!/usr/bin/env python3
"""Specialized LaMa AI Watermark Remover for 1376x768 Gemini images.

Watermark coordinates: (1254, 646) to (1304, 700).
Uses precise shape-based mask and LaMa AI inpainting.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path
from tqdm import tqdm

from gemini_unmark.lama import LamaInpainter, process_image_lama

DEFAULT_BOX = (1254, 646, 1304, 700)

SUPPORTED_EXTS = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff"}


def collect_images(inputs: list[str], recursive: bool = False):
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
            print(f"Skipping (not found / unsupported): {p}", file=sys.stderr)
    return items


def main():
    parser = argparse.ArgumentParser(
        description="Specialized LaMa AI Watermark Remover for 1376x768 Gemini images."
    )
    parser.add_argument("inputs", nargs="+", help="Image files or directories to process")
    parser.add_argument("-o", "--output", default="cleaned", help="Output directory (default: ./cleaned)")
    parser.add_argument("-r", "--recursive", action="store_true", help="Process subdirectories recursively")
    parser.add_argument(
        "--format",
        choices=["keep", "jpg", "png"],
        default="keep",
        help="Export format (keep original, jpg, or png)",
    )
    parser.add_argument("--quality", type=int, default=95, help="JPEG quality (default: 95)")
    parser.add_argument("--grow", type=int, default=3, help="Extra mask dilation pixels (default: 3)")
    parser.add_argument("--box", nargs=4, type=int, default=list(DEFAULT_BOX),
                        metavar=("X0", "Y0", "X1", "Y1"),
                        help=f"Watermark coordinates (default: {' '.join(map(str, DEFAULT_BOX))})")
    parser.add_argument("--suffix", default="", help="Suffix to add to output filename (e.g. _clean)")
    parser.add_argument("--overwrite", action="store_true", help="Overwrite existing output files")
    parser.add_argument("--model", help="Custom path to lama.onnx model")

    args = parser.parse_args()

    items = collect_images(args.inputs, args.recursive)
    if not items:
        print("No supported images found to process.")
        return 0

    out_dir = Path(args.output)
    box = tuple(args.box)

    print(f"Found {len(items)} image(s) to process.")
    print(f"Watermark coordinates: {box}")
    print(f"Output folder: {out_dir}")

    # Initialize LaMa inpainter once for all images (fast batch execution)
    inpainter = LamaInpainter(model_path=args.model)

    ok = 0
    err = 0
    skipped = 0

    for src, rel in tqdm(items, desc="Cleaning images", unit="img"):
        # Determine output file name and extension
        stem = rel.stem + args.suffix
        ext = rel.suffix
        if args.format == "jpg":
            ext = ".jpg"
        elif args.format == "png":
            ext = ".png"

        dst = out_dir / rel.with_name(stem + ext)
        if dst.exists() and not args.overwrite:
            skipped += 1
            continue

        try:
            process_image_lama(
                src_path=src,
                dst_path=dst,
                inpainter=inpainter,
                box=box,
                grow=args.grow,
                quality=args.quality,
            )
            ok += 1
        except Exception as e:
            err += 1
            tqdm.write(f"Error processing {src.name}: {e}")

    print(f"\nDone: {ok} cleaned, {err} failed, {skipped} skipped.")
    print(f"Output saved to: {out_dir.resolve()}")
    return 1 if err > 0 else 0


if __name__ == "__main__":
    raise SystemExit(main())
