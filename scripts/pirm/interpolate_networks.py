from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import torch
from models.generator_esrgan import ESRGANGenerator
import os


def checkpoint_state(ckpt):
    if "model" in ckpt:
        return ckpt["model"]
    if "G" in ckpt:
        return ckpt["G"]
    return ckpt


def interpolate_generators(psnr_ckpt, esrgan_ckpt, alpha, save_path, device='cpu'):
    device = torch.device(device)

    G_psnr = ESRGANGenerator().to(device)
    G_esrgan = ESRGANGenerator().to(device)

    ckpt_psnr = torch.load(psnr_ckpt, map_location=device, weights_only=False)
    ckpt_esrgan = torch.load(esrgan_ckpt, map_location=device, weights_only=False)

    G_psnr.load_state_dict(checkpoint_state(ckpt_psnr))
    G_esrgan.load_state_dict(checkpoint_state(ckpt_esrgan))

    state_interp = {}
    state_psnr = G_psnr.state_dict()
    state_esrgan = G_esrgan.state_dict()

    for k in state_psnr.keys():
        state_interp[k] = (1 - alpha) * state_psnr[k] + alpha * state_esrgan[k]

    dirname = os.path.dirname(save_path)
    if dirname:
        os.makedirs(dirname, exist_ok=True)
    torch.save({'model': state_interp, 'alpha': alpha}, save_path)
    print(f"Modèle interpolé sauvegardé dans {save_path}")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--psnr_ckpt', type=str, required=True)
    parser.add_argument('--esrgan_ckpt', type=str, required=True)
    parser.add_argument('--alpha', type=float, default=0.5)
    parser.add_argument('--save_path', type=str, default='./checkpoints_interp/interp.pth')
    args = parser.parse_args()

    interpolate_generators(args.psnr_ckpt, args.esrgan_ckpt,
                           args.alpha, args.save_path)
