#!/usr/bin/env python3
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import argparse
from pathlib import Path

import numpy as np
from PIL import Image


IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".bmp", ".webp"}


def image_paths(root):
    return sorted(
        p for p in Path(root).iterdir()
        if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES
    )


def blend(a_path, b_path, alpha):
    a_img = Image.open(a_path).convert("RGB")
    a = np.asarray(a_img, dtype=np.float32)
    b_img = Image.open(b_path).convert("RGB")
    if b_img.size != a_img.size:
        b_img = b_img.resize(a_img.size, Image.BICUBIC)
    b = np.asarray(b_img, dtype=np.float32)
    out = (1.0 - alpha) * a + alpha * b
    out = np.clip(out, 0, 255).round().astype(np.uint8)
    return Image.fromarray(out, mode="RGB")


def main():
    parser = argparse.ArgumentParser(
        description="Image interpolation between two SR result folders."
    )
    parser.add_argument("--a_dir", required=True, help="First image folder, usually PSNR-oriented results.")
    parser.add_argument("--b_dir", required=True, help="Second image folder, usually perceptual/GAN results.")
    parser.add_argument("--out_dir", required=True)
    parser.add_argument("--alpha", type=float, default=0.8)
    args = parser.parse_args()

    if not 0 <= args.alpha <= 1:
        raise ValueError("alpha doit etre dans [0, 1].")

    a_dir = Path(args.a_dir)
    b_dir = Path(args.b_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    written = 0
    for a_path in image_paths(a_dir):
        b_path = b_dir / a_path.name
        if not b_path.exists():
            continue
        blend(a_path, b_path, args.alpha).save(out_dir / a_path.name)
        written += 1

    print(f"[OK] {written} images interpolees dans {out_dir}")


if __name__ == "__main__":
    main()
