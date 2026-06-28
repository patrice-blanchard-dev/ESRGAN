#!/usr/bin/env python3
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import os
import math
import argparse
from glob import glob

import torch
from PIL import Image
import torchvision.transforms.functional as TF

from models.generator_esrgan import ESRGANGenerator


def calc_psnr(sr, hr, eps=1e-10):
    """
    sr, hr : tensors [C,H,W] dans [0,1] (sur CPU)
    PSNR = 10 * log10(1 / MSE)
    """
    mse = torch.mean((sr - hr) ** 2).item()
    if mse < eps:
        return float('inf')
    return 10 * math.log10(1.0 / mse)


def load_generator(ckpt_path, device):
    """
    Charge le générateur ESRGAN à partir d'un checkpoint.
    Gère le cas où le dict s'appelle 'model' ou 'G'.
    """
    G = ESRGANGenerator().to(device)
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)

    # Checkpoint de train_psnr.py : {'model': state_dict, ...}
    # Checkpoint de train_esrgan.py : {'G': state_dict, ...}
    state = ckpt.get('model', ckpt.get('G', ckpt))
    G.load_state_dict(state)
    G.eval()
    return G


def prepare_pair(hr_path, scale=4):
    """
    Charge une HR, recadre pour être divisible par 'scale',
    génère la LR par downsampling bicubique ×4.

    Retourne (lr_tensor, hr_tensor) dans [0,1], sur CPU.
    """
    img_hr = Image.open(hr_path).convert('RGB')
    w, h = img_hr.size
    w_mod = w - (w % scale)
    h_mod = h - (h % scale)
    if w_mod != w or h_mod != h:
        img_hr = img_hr.crop((0, 0, w_mod, h_mod))

    # downsampling bicubique ×4
    lr_w, lr_h = w_mod // scale, h_mod // scale
    img_lr = img_hr.resize((lr_w, lr_h), Image.BICUBIC)

    hr_tensor = TF.to_tensor(img_hr)   # [C,H,W], CPU
    lr_tensor = TF.to_tensor(img_lr)   # [C,h,w], CPU
    return lr_tensor, hr_tensor


def eval_psnr_on_val(hr_val_dir, ckpt_paths, device='cuda', scale=4):
    device = torch.device(device if torch.cuda.is_available() else 'cpu')
    hr_paths = sorted(glob(os.path.join(hr_val_dir, '*')))

    print(f"[INFO] {len(hr_paths)} images trouvées dans {hr_val_dir}")

    for ckpt_path in ckpt_paths:
        print(f"\n=== Évaluation PSNR pour checkpoint : {ckpt_path} ===")
        G = load_generator(ckpt_path, device)

        psnrs = []
        with torch.no_grad():
            for hr_path in hr_paths:
                lr, hr = prepare_pair(hr_path, scale=scale)

                # envoyer LR sur GPU, HR aussi pour l’inférence
                lr = lr.unsqueeze(0).to(device)  # [1,C,h,w]
                hr = hr.to(device)               # [C,H,W]

                # SR générée par le modèle
                sr = G(lr).clamp(0.0, 1.0).squeeze(0)  # [C,H',W'] sur device
                # aligner les tailles au cas où
                c, h_hr, w_hr = hr.shape
                c2, h_sr, w_sr = sr.shape
                h_min = min(h_hr, h_sr)
                w_min = min(w_hr, w_sr)

                hr_c = hr[:, :h_min, :w_min]
                sr_c = sr[:, :h_min, :w_min]

                # pour PSNR, on ramène les deux sur CPU
                hr_c = hr_c.cpu()
                sr_c = sr_c.cpu()

                psnr = calc_psnr(sr_c, hr_c)
                psnrs.append(psnr)

        mean_psnr = sum(psnrs) / len(psnrs)
        print(f"[RESULT] PSNR moyen sur validation : {mean_psnr:.3f} dB")


def main():
    parser = argparse.ArgumentParser(
        description="Évaluer le PSNR sur un dossier de validation HR pour plusieurs checkpoints."
    )
    parser.add_argument('--hr_val_dir', type=str, required=True,
                        help='Dossier des images HR de validation (ex: DIV2K_valid_HR)')
    parser.add_argument('--ckpts', type=str, nargs='+', required=True,
                        help='Liste des checkpoints à évaluer.')
    parser.add_argument('--device', type=str, default='cuda',
                        help='cuda ou cpu (défaut: cuda).')
    args = parser.parse_args()

    eval_psnr_on_val(args.hr_val_dir, args.ckpts, device=args.device)


if __name__ == "__main__":
    main()

