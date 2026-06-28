#!/usr/bin/env python3
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


# [HR | Bicubique | SR-PSNR]
import os
import argparse
from glob import glob

import torch
from PIL import Image
import torchvision.transforms.functional as TF

from models.generator_esrgan import ESRGANGenerator


def load_generator(ckpt_path, device):
    G = ESRGANGenerator().to(device)
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    state = ckpt.get('model', ckpt.get('G', ckpt))
    G.load_state_dict(state)
    G.eval()
    return G


def prepare_pair(hr_path, scale=4):
    img_hr = Image.open(hr_path).convert('RGB')
    w, h = img_hr.size
    w_mod = w - (w % scale)
    h_mod = h - (h % scale)
    if w_mod != w or h_mod != h:
        img_hr = img_hr.crop((0, 0, w_mod, h_mod))

    lr_w, lr_h = w_mod // scale, h_mod // scale
    img_lr = img_hr.resize((lr_w, lr_h), Image.BICUBIC)
    return img_lr, img_hr  # PIL images


def make_triptych(img_hr, img_bicubic, img_sr):
    """
    Concatène horizontalement HR | Bicubique | SR
    """
    w, h = img_hr.size
    triptych = Image.new('RGB', (w * 3, h))
    triptych.paste(img_hr, (0, 0))
    triptych.paste(img_bicubic, (w, 0))
    triptych.paste(img_sr, (2 * w, 0))
    return triptych


def main():
    parser = argparse.ArgumentParser(
        description="Comparer visuellement HR vs Bicubique vs SR-PSNR."
    )
    parser.add_argument('--hr_val_dir', type=str, required=True,
                        help='Dossier HR de validation (ex: DIV2K_valid_HR).')
    parser.add_argument('--ckpt', type=str, required=True,
                        help='Checkpoint du modèle PSNR.')
    parser.add_argument('--out_dir', type=str, default='./vis_compare_psnr',
                        help='Dossier de sortie pour les images comparatives.')
    parser.add_argument('--num_images', type=int, default=10,
                        help='Nombre d’images de validation à traiter.')
    parser.add_argument('--device', type=str, default='cuda')
    args = parser.parse_args()

    device = torch.device(args.device if torch.cuda.is_available() else 'cpu')
    G = load_generator(args.ckpt, device)

    hr_paths = sorted(glob(os.path.join(args.hr_val_dir, '*')))
    hr_paths = hr_paths[:args.num_images]

    os.makedirs(args.out_dir, exist_ok=True)

    with torch.no_grad():
        for hr_path in hr_paths:
            img_lr, img_hr = prepare_pair(hr_path, scale=4)
            w, h = img_hr.size

            # Bicubique : upsample LR -> HR
            img_bicubic = img_lr.resize((w, h), Image.BICUBIC)

            # SR par le modèle
            lr_tensor = TF.to_tensor(img_lr).unsqueeze(0).to(device)
            sr_tensor = G(lr_tensor).clamp(0.0, 1.0).squeeze(0).cpu()
            img_sr = TF.to_pil_image(sr_tensor)

            triptych = make_triptych(img_hr, img_bicubic, img_sr)

            base = os.path.basename(hr_path)
            name, ext = os.path.splitext(base)
            out_path = os.path.join(args.out_dir, f"{name}_compare.png")
            triptych.save(out_path)
            print(f"[OK] Sauvé : {out_path}")


if __name__ == "__main__":
    main()
