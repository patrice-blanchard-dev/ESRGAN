#!/usr/bin/env python3
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import os
import argparse

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader

from models.generator_esrgan import ESRGANGenerator
from data.datasets import SRDatasetX4


def train_overfit(
    hr_dir,
    num_images=8,
    num_iters=20_000,
    batch_size=4,
    lr_init=2e-4,
    patch_size=128,
    scale=4,
    device='cuda'
):
    device = torch.device(device if torch.cuda.is_available() else 'cpu')

    dataset = SRDatasetX4(hr_dir=hr_dir, patch_size=patch_size, scale=scale)
    # on garde seulement num_images
    dataset.hr_paths = dataset.hr_paths[:num_images]
    print(f"[INFO] Dataset overfit sur {len(dataset.hr_paths)} images.")

    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True,
                        num_workers=0, pin_memory=device.type == 'cuda')

    model = ESRGANGenerator().to(device)
    criterion = nn.L1Loss()
    optimizer = optim.Adam(model.parameters(), lr=lr_init, betas=(0.9, 0.999))

    it = 0
    model.train()

    while it < num_iters:
        for lr_img, hr_img in loader:
            it += 1
            lr_img = lr_img.to(device)
            hr_img = hr_img.to(device)

            sr_img = model(lr_img)
            loss = criterion(sr_img, hr_img)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            if it % 100 == 0:
                print(f"[OVERFIT] iter {it}/{num_iters}, L1={loss.item():.6f}")

            if it >= num_iters:
                break

    print("[OK] Entraînement overfit terminé.")


def main():
    parser = argparse.ArgumentParser(
        description="Test d'overfit PSNR sur un petit sous-ensemble."
    )
    parser.add_argument('--hr_dir', type=str, required=True,
                        help='Dossier HR (par ex. DIV2K_train_HR).')
    parser.add_argument('--num_images', type=int, default=8,
                        help='Nombre d’images pour l’overfit.')
    parser.add_argument('--num_iters', type=int, default=20000,
                        help='Nombre d’itérations.')
    parser.add_argument('--batch_size', type=int, default=4)
    parser.add_argument('--device', type=str, default='cuda')
    args = parser.parse_args()

    train_overfit(
        hr_dir=args.hr_dir,
        num_images=args.num_images,
        num_iters=args.num_iters,
        batch_size=args.batch_size,
        device=args.device
    )


if __name__ == "__main__":
    main()
