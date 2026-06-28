#!/usr/bin/env python3
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import argparse
import math
import os
from glob import glob

import numpy as np
import torch
import torchvision.transforms.functional as TF
from PIL import Image
from skimage.metrics import structural_similarity

from models.generator_esrgan import ESRGANGenerator


def rgb_to_y(img):
    img = img.astype(np.float64)
    return 16.0 + (65.481 * img[..., 0] + 128.553 * img[..., 1] + 24.966 * img[..., 2]) / 255.0


def crop_border(img, border):
    if border <= 0:
        return img
    return img[border:-border, border:-border]


def calc_psnr(sr, hr):
    mse = np.mean((sr - hr) ** 2)
    if mse == 0:
        return float("inf")
    return 20 * math.log10(255.0 / math.sqrt(mse))


def prepare_pair(hr_path, scale):
    img_hr = Image.open(hr_path).convert("RGB")
    w, h = img_hr.size
    w -= w % scale
    h -= h % scale
    img_hr = img_hr.crop((0, 0, w, h))
    img_lr = img_hr.resize((w // scale, h // scale), Image.BICUBIC)
    return TF.to_tensor(img_lr).unsqueeze(0), np.array(img_hr)


def load_generator(ckpt_path, device):
    model = ESRGANGenerator().to(device)
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    state = ckpt.get("G", ckpt.get("model", ckpt))
    model.load_state_dict(state)
    model.eval()
    return model


@torch.no_grad()
def evaluate(ckpt_path, hr_dir, device, scale=4, y_channel=True, crop=4, max_images=None):
    model = load_generator(ckpt_path, device)
    hr_paths = sorted(glob(os.path.join(hr_dir, "*")))
    if max_images is not None:
        hr_paths = hr_paths[:max_images]
    psnr_vals, ssim_vals = [], []

    for hr_path in hr_paths:
        lr, hr = prepare_pair(hr_path, scale)
        sr = model(lr.to(device)).clamp(0, 1).squeeze(0).cpu()
        sr = np.array(TF.to_pil_image(sr))

        h = min(hr.shape[0], sr.shape[0])
        w = min(hr.shape[1], sr.shape[1])
        hr = hr[:h, :w]
        sr = sr[:h, :w]

        if y_channel:
            hr_eval = rgb_to_y(hr)
            sr_eval = rgb_to_y(sr)
        else:
            hr_eval = hr.astype(np.float64)
            sr_eval = sr.astype(np.float64)

        hr_eval = crop_border(hr_eval, crop)
        sr_eval = crop_border(sr_eval, crop)

        psnr_vals.append(calc_psnr(sr_eval, hr_eval))
        ssim_vals.append(
            structural_similarity(
                hr_eval,
                sr_eval,
                channel_axis=None if y_channel else 2,
                data_range=255.0,
            )
        )

    return float(np.mean(psnr_vals)), float(np.mean(ssim_vals)), len(hr_paths)


def main():
    parser = argparse.ArgumentParser(
        description="Evaluate ESRGAN checkpoints on full validation images."
    )
    parser.add_argument("--hr_dir", required=True)
    parser.add_argument("--ckpt_dir", required=True)
    parser.add_argument("--scale", type=int, default=4)
    parser.add_argument("--crop", type=int, default=4)
    parser.add_argument("--rgb", action="store_true", help="Evaluate RGB instead of the standard Y channel.")
    parser.add_argument("--max_images", type=int, default=None)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    y_channel = not args.rgb

    for ckpt in sorted(os.listdir(args.ckpt_dir)):
        if not ckpt.endswith(".pth"):
            continue
        path = os.path.join(args.ckpt_dir, ckpt)
        psnr, ssim, count = evaluate(
            path,
            args.hr_dir,
            device,
            scale=args.scale,
            y_channel=y_channel,
            crop=args.crop,
            max_images=args.max_images,
        )
        space = "Y" if y_channel else "RGB"
        print(f"{ckpt} | images={count} | {space} PSNR={psnr:.2f} | SSIM={ssim:.4f}")


if __name__ == "__main__":
    main()
