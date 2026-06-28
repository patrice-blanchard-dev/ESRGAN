#!/usr/bin/env python3
import argparse
from glob import glob
from pathlib import Path
import sys

import numpy as np
from PIL import Image
from skimage.metrics import structural_similarity


PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.eval.eval_checkpoints import calc_psnr, crop_border, rgb_to_y


def evaluate_bicubic(hr_dir: str, scale: int = 4, crop: int = 4) -> tuple[float, float, int]:
    psnr_values = []
    ssim_values = []
    paths = sorted(glob(str(Path(hr_dir) / "*")))

    for path in paths:
        hr_image = Image.open(path).convert("RGB")
        width, height = hr_image.size
        width -= width % scale
        height -= height % scale
        hr_image = hr_image.crop((0, 0, width, height))

        lr_image = hr_image.resize((width // scale, height // scale), Image.BICUBIC)
        sr_image = lr_image.resize((width, height), Image.BICUBIC)

        hr_y = crop_border(rgb_to_y(np.asarray(hr_image)), crop)
        sr_y = crop_border(rgb_to_y(np.asarray(sr_image)), crop)
        psnr_values.append(calc_psnr(sr_y, hr_y))
        ssim_values.append(structural_similarity(hr_y, sr_y, data_range=255.0))

    return float(np.mean(psnr_values)), float(np.mean(ssim_values)), len(paths)


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate the bicubic x4 baseline on the Y channel.")
    parser.add_argument("--hr_dir", required=True)
    parser.add_argument("--scale", type=int, default=4)
    parser.add_argument("--crop", type=int, default=4)
    args = parser.parse_args()

    psnr, ssim, count = evaluate_bicubic(args.hr_dir, args.scale, args.crop)
    print(
        f"bicubic_x{args.scale} | images={count} | Y PSNR={psnr:.2f} | "
        f"SSIM={ssim:.4f} | crop={args.crop}"
    )


if __name__ == "__main__":
    main()
