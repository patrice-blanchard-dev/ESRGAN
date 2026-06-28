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


def match_lr(sr_path, lr_dir):
    stem = sr_path.stem[:-2] if sr_path.stem.endswith("x4") else sr_path.stem
    candidates = [
        lr_dir / sr_path.name,
        lr_dir / f"{stem}x4{sr_path.suffix}",
        lr_dir / f"{stem}{sr_path.suffix}",
    ]
    candidates.extend(lr_dir.glob(stem + "*"))
    for path in candidates:
        if path.exists():
            return path
    raise FileNotFoundError(f"Aucune LR correspondante pour {sr_path.name}")


def pil_to_float(img):
    return np.asarray(img.convert("RGB"), dtype=np.float32)


def float_to_pil(arr):
    arr = np.clip(arr, 0, 255).round().astype(np.uint8)
    return Image.fromarray(arr, mode="RGB")


def back_project(sr_img, lr_img, scale=4, iterations=10, step=1.0):
    sr = pil_to_float(sr_img)
    lr = pil_to_float(lr_img)
    lr_size = lr_img.size
    sr_size = sr_img.size

    for _ in range(iterations):
        sr_down = float_to_pil(sr).resize(lr_size, Image.BICUBIC)
        residual_lr = lr - pil_to_float(sr_down)
        residual_hr = Image.fromarray(
            np.clip(residual_lr + 128.0, 0, 255).astype(np.uint8),
            mode="RGB",
        ).resize(sr_size, Image.BICUBIC)
        residual_hr = pil_to_float(residual_hr) - 128.0
        sr = sr + step * residual_hr

    expected_size = (lr_size[0] * scale, lr_size[1] * scale)
    if sr_size != expected_size:
        sr = pil_to_float(float_to_pil(sr).resize(expected_size, Image.BICUBIC))
    return float_to_pil(sr)


def main():
    parser = argparse.ArgumentParser(
        description="Iterative back-projection post-processing for PIRM-style ESRGAN outputs."
    )
    parser.add_argument("--sr_dir", required=True)
    parser.add_argument("--lr_dir", required=True)
    parser.add_argument("--out_dir", required=True)
    parser.add_argument("--scale", type=int, default=4)
    parser.add_argument("--iterations", type=int, default=10)
    parser.add_argument("--step", type=float, default=1.0)
    args = parser.parse_args()

    sr_dir = Path(args.sr_dir)
    lr_dir = Path(args.lr_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    for sr_path in image_paths(sr_dir):
        lr_path = match_lr(sr_path, lr_dir)
        sr_img = Image.open(sr_path).convert("RGB")
        lr_img = Image.open(lr_path).convert("RGB")
        out = back_project(
            sr_img,
            lr_img,
            scale=args.scale,
            iterations=args.iterations,
            step=args.step,
        )
        out.save(out_dir / sr_path.name)

    print(f"[OK] Back-projection sauvegardee dans {out_dir}")


if __name__ == "__main__":
    main()
