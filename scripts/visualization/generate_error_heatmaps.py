#!/usr/bin/env python3
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import os
import argparse
from glob import glob

import torch
from PIL import Image
import torchvision.transforms.functional as TF
import matplotlib.pyplot as plt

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
    return img_lr, img_hr


def main():
    parser = argparse.ArgumentParser(
        description="Générer des heatmaps d'erreur |SR - HR| pour un modèle PSNR."
    )
    parser.add_argument('--hr_val_dir', type=str, required=True,
                        help='Dossier HR de validation (ex: DIV2K_valid_HR).')
    parser.add_argument('--ckpt', type=str, required=True,
                        help='Checkpoint du modèle PSNR.')
    parser.add_argument('--out_dir', type=str, default='./error_heatmaps',
                        help='Dossier de sortie pour les heatmaps.')
    parser.add_argument('--num_images', type=int, default=5,
                        help='Nombre d’images à traiter.')
    parser.add_argument('--device', type=str, default='cuda')
    args = parser.parse_args()

    device = torch.device(args.device if torch.cuda.is_available() else 'cpu')
    G = load_generator(args.ckpt, device)
    os.makedirs(args.out_dir, exist_ok=True)

    hr_paths = sorted(glob(os.path.join(args.hr_val_dir, '*')))
    hr_paths = hr_paths[:args.num_images]

    with torch.no_grad():
        for hr_path in hr_paths:
            img_lr, img_hr = prepare_pair(hr_path, scale=4)

            # tensors
            lr_tensor = TF.to_tensor(img_lr).unsqueeze(0).to(device)
            hr_tensor = TF.to_tensor(img_hr)  # CPU

            # SR sur GPU
            sr_tensor = G(lr_tensor).clamp(0.0, 1.0).squeeze(0).cpu()

            # aligner tailles
            c, h_hr, w_hr = hr_tensor.shape
            c2, h_sr, w_sr = sr_tensor.shape
            h = min(h_hr, h_sr)
            w = min(w_hr, w_sr)

            hr_c = hr_tensor[:, :h, :w]   # CPU
            sr_c = sr_tensor[:, :h, :w]   # CPU

            # erreur moyenne par pixel
            err = (sr_c - hr_c).abs().mean(0).numpy()

            # normalisation pour affichage
            err_norm = err / (err.max() + 1e-8)

            base = os.path.basename(hr_path)
            name, _ = os.path.splitext(base)

            # affichage
            fig, axs = plt.subplots(1, 2, figsize=(8, 4))

            axs[0].imshow(img_hr)
            axs[0].set_title("HR")
            axs[0].axis('off')

            im = axs[1].imshow(err_norm, cmap='hot')
            axs[1].set_title("|SR - HR| (normalisé)")
            axs[1].axis('off')

            fig.colorbar(im, ax=axs[1], fraction=0.046, pad=0.04)

            out_path = os.path.join(args.out_dir, f"{name}_heatmap.png")
            plt.tight_layout()
            plt.savefig(out_path, dpi=150)
            plt.close(fig)

            print(f"[OK] Heatmap sauvegardée : {out_path}")


if __name__ == "__main__":
    main()

