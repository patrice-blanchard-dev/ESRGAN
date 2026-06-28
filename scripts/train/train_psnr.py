from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import os
import math
import torch
import torch.nn as nn
import torch.optim as optim
from torch.amp import GradScaler, autocast
from torch.utils.data import DataLoader
from tqdm import tqdm

from models.generator_esrgan import ESRGANGenerator
from data.datasets import SRDatasetX4
from utils.image_utils import save_checkpoint
from utils.reproducibility import seed_everything, seed_worker


def train_psnr(
    hr_dir,
    save_dir='./checkpoints_psnr',
    num_iters=400_000,
    batch_size=16,
    lr_init=2e-4,
    patch_size=128,
    scale=4,
    device='cuda',
    num_workers=8,
    accum_steps=1,
    amp=True,
    seed=42,
    deterministic=False,
):
    if accum_steps < 1:
        raise ValueError("accum_steps doit etre >= 1.")
    seed_everything(seed, deterministic=deterministic)
    device = torch.device(device if torch.cuda.is_available() else 'cpu')
    use_amp = amp and device.type == 'cuda'
    if device.type == 'cuda' and not deterministic:
        torch.backends.cudnn.benchmark = True

    # Dataset et DataLoader
    dataset = SRDatasetX4(hr_dir=hr_dir, patch_size=patch_size, scale=scale)
    generator = torch.Generator()
    generator.manual_seed(seed)
    loader_kwargs = {
        'batch_size': batch_size,
        'shuffle': True,
        'num_workers': num_workers,
        'pin_memory': device.type == 'cuda',
        'worker_init_fn': seed_worker,
        'generator': generator,
    }
    if num_workers > 0:
        loader_kwargs.update({'persistent_workers': True, 'prefetch_factor': 4})
    loader = DataLoader(dataset, **loader_kwargs)

    # Modèle
    model = ESRGANGenerator().to(device)
    criterion = nn.L1Loss()
    optimizer = optim.Adam(model.parameters(), lr=lr_init, betas=(0.9, 0.999))
    scaler = GradScaler("cuda", enabled=use_amp)

    lr = lr_init
    it = 0
    micro_it = 0
    model.train()
    optimizer.zero_grad(set_to_none=True)

    pbar = tqdm(total=num_iters, initial=it, desc="PSNR", unit="iter", dynamic_ncols=True)
    last_loss = None

    while it < num_iters:
        for lr_img, hr_img in loader:
            micro_it += 1
            lr_img = lr_img.to(device, non_blocking=True)
            hr_img = hr_img.to(device, non_blocking=True)

            with autocast("cuda", enabled=use_amp):
                sr_img = model(lr_img)
                loss = criterion(sr_img, hr_img)
                loss_to_backward = loss / accum_steps

            scaler.scale(loss_to_backward).backward()

            if micro_it % accum_steps != 0:
                continue

            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad(set_to_none=True)
            it += 1
            last_loss = loss.item()
            pbar.update(1)
            pbar.set_postfix({"L1": f"{last_loss:.6f}", "lr": f"{optimizer.param_groups[0]['lr']:.2e}"})

            # Scheduler: decay tous les 2e5 itérations
            if it in [200_000, 400_000]:
                lr *= 0.5
                for param_group in optimizer.param_groups:
                    param_group['lr'] = lr

            if it % 1000 == 0:
                pbar.write(f"[PSNR] iter {it}/{num_iters}, loss L1={last_loss:.6f}")

            if it % 50_000 == 0:
                ckpt_path = os.path.join(save_dir, f'psnr_iter_{it}.pth')
                save_checkpoint({'model': model.state_dict(),
                                 'optimizer': optimizer.state_dict(),
                                 'iter': it},
                                ckpt_path)

            if it >= num_iters:
                break

    pbar.close()

    # Sauvegarde finale
    ckpt_path = os.path.join(save_dir, 'psnr_final.pth')
    save_checkpoint({'model': model.state_dict(),
                     'optimizer': optimizer.state_dict(),
                     'iter': it},
                    ckpt_path)
    print(f"Pré-entraînement PSNR terminé. Modèle sauvegardé dans {ckpt_path}")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--hr_dir', type=str, required=True,
                        help='Dossier des images HR')
    parser.add_argument('--save_dir', type=str, default='./checkpoints_psnr')
    parser.add_argument('--num_iters', type=int, default=400_000)
    parser.add_argument('--batch_size', type=int, default=16)
    parser.add_argument('--patch_size', type=int, default=128)
    parser.add_argument('--num_workers', type=int, default=8)
    parser.add_argument('--accum_steps', type=int, default=1)
    parser.add_argument('--no_amp', action='store_true')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--deterministic', action='store_true')
    args = parser.parse_args()

    train_psnr(hr_dir=args.hr_dir,
               save_dir=args.save_dir,
               num_iters=args.num_iters,
               batch_size=args.batch_size,
               patch_size=args.patch_size,
               num_workers=args.num_workers,
               accum_steps=args.accum_steps,
               amp=not args.no_amp,
               seed=args.seed,
               deterministic=args.deterministic)
