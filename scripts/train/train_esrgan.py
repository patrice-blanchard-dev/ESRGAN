from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import os
import torch
import torch.optim as optim
from torch.amp import GradScaler, autocast
from torch.utils.data import DataLoader
from tqdm import tqdm

from models.generator_esrgan import ESRGANGenerator
from models.discriminator_ragan import DiscriminatorVGG128
from losses.perceptual_loss import PerceptualLoss
from losses.gan_loss import RelativisticAverageGANLoss
from data.datasets import SRDatasetX4
from utils.image_utils import save_checkpoint
from utils.reproducibility import seed_everything, seed_worker


def train_esrgan(
    hr_dir: str,
    psnr_ckpt: str,
    save_dir: str = "./checkpoints_esrgan",
    num_iters: int = 300_000,
    batch_size: int = 16,
    patch_size: int = 128,
    scale: int = 4,
    lr_g: float = 1e-4,
    lr_d: float = 1e-4,
    lambda_gan: float = 5e-3,  # λ dans ESRGAN
    eta_l1: float = 1e-2,      # η dans ESRGAN
    device: str = "cuda",
    num_workers: int = 8,
    accum_steps: int = 1,
    amp: bool = True,
    seed: int = 42,
    deterministic: bool = False,
):
    if accum_steps < 1:
        raise ValueError("accum_steps doit etre >= 1.")
    seed_everything(seed, deterministic=deterministic)
    device = torch.device(device if torch.cuda.is_available() else "cpu")
    use_amp = amp and device.type == "cuda"
    if device.type == "cuda" and not deterministic:
        torch.backends.cudnn.benchmark = True
    os.makedirs(save_dir, exist_ok=True)

    # Dataset
    dataset = SRDatasetX4(hr_dir=hr_dir, patch_size=patch_size, scale=scale)
    generator = torch.Generator()
    generator.manual_seed(seed)
    loader_kwargs = {
        "batch_size": batch_size,
        "shuffle": True,
        "num_workers": num_workers,
        "pin_memory": device.type == "cuda",
        "worker_init_fn": seed_worker,
        "generator": generator,
    }
    if num_workers > 0:
        loader_kwargs.update({"persistent_workers": True, "prefetch_factor": 4})
    loader = DataLoader(dataset, **loader_kwargs)

    # Modèles
    G = ESRGANGenerator().to(device)
    D = DiscriminatorVGG128().to(device)

    # Charger G pré-entraîné (PSNR)
    ckpt = torch.load(psnr_ckpt, map_location=device, weights_only=False)
    if "model" not in ckpt:
        raise KeyError("Le checkpoint PSNR doit contenir la clé 'model' (state_dict du générateur).")
    G.load_state_dict(ckpt["model"])

    # Pertes
    perceptual_loss = PerceptualLoss(layer_name="relu5_4").to(device)
    gan_loss = RelativisticAverageGANLoss()
    l1_loss = torch.nn.L1Loss()

    # Optimizers (Adam)
    opt_G = optim.Adam(G.parameters(), lr=lr_g, betas=(0.9, 0.999))
    opt_D = optim.Adam(D.parameters(), lr=lr_d, betas=(0.9, 0.999))
    scaler = GradScaler("cuda", enabled=use_amp)

    # LR schedule ESRGAN (÷2 aux itérations indiquées)
    lr_steps = {50_000, 100_000, 200_000, 300_000}

    it = 0
    micro_it = 0
    G.train()
    D.train()
    opt_G.zero_grad(set_to_none=True)
    opt_D.zero_grad(set_to_none=True)

    pbar = tqdm(total=num_iters, initial=it, desc="ESRGAN", unit="iter", dynamic_ncols=True)
    last_losses = {}

    while it < num_iters:
        for lr_img, hr_img in loader:
            micro_it += 1
            lr_img = lr_img.to(device, non_blocking=True)
            hr_img = hr_img.to(device, non_blocking=True)

            # --------------------
            # 1) Update D
            # --------------------
            with torch.no_grad():
                with autocast("cuda", enabled=use_amp):
                    sr_img = G(lr_img)

            with autocast("cuda", enabled=use_amp):
                real_logits = D(hr_img)
                fake_logits = D(sr_img)
                loss_D = gan_loss.d_loss(real_logits, fake_logits)
                loss_D_to_backward = loss_D / accum_steps

            scaler.scale(loss_D_to_backward).backward()

            # --------------------
            # 2) Update G
            # --------------------
            for p in D.parameters():
                p.requires_grad_(False)

            with autocast("cuda", enabled=use_amp):
                sr_img = G(lr_img)
                with torch.no_grad():
                    real_logits = D(hr_img)
                fake_logits = D(sr_img)

                loss_G_gan = gan_loss.g_loss(real_logits, fake_logits)
                loss_G_percep = perceptual_loss(sr_img, hr_img)
                loss_G_l1 = l1_loss(sr_img, hr_img)

                # L_G = L_percep + λ * L_G^Ra + η * L1
                loss_G = loss_G_percep + lambda_gan * loss_G_gan + eta_l1 * loss_G_l1
                loss_G_to_backward = loss_G / accum_steps

            scaler.scale(loss_G_to_backward).backward()

            for p in D.parameters():
                p.requires_grad_(True)

            if micro_it % accum_steps != 0:
                continue

            scaler.step(opt_D)
            scaler.step(opt_G)
            scaler.update()
            opt_D.zero_grad(set_to_none=True)
            opt_G.zero_grad(set_to_none=True)
            it += 1
            last_losses = {
                "G": loss_G.item(),
                "D": loss_D.item(),
                "per": loss_G_percep.item(),
                "gan": loss_G_gan.item(),
                "l1": loss_G_l1.item(),
            }
            pbar.update(1)
            pbar.set_postfix({
                "G": f"{last_losses['G']:.4f}",
                "D": f"{last_losses['D']:.4f}",
                "lrG": f"{opt_G.param_groups[0]['lr']:.2e}",
            })

            # Scheduler
            if it in lr_steps:
                for pg in opt_G.param_groups:
                    pg["lr"] *= 0.5
                for pg in opt_D.param_groups:
                    pg["lr"] *= 0.5

            # Logs
            if it % 1000 == 0:
                lrG = opt_G.param_groups[0]["lr"]
                lrD = opt_D.param_groups[0]["lr"]
                pbar.write(
                    f"[ESRGAN] iter {it}/{num_iters} "
                    f"lrG={lrG:.2e} lrD={lrD:.2e} "
                    f"L_G={last_losses['G']:.4f} "
                    f"(per={last_losses['per']:.4f}, gan={last_losses['gan']:.4f}, l1={last_losses['l1']:.4f}) "
                    f"L_D={last_losses['D']:.4f}"
                )

            # Checkpoints
            if it % 50_000 == 0:
                ckpt_path = os.path.join(save_dir, f"esrgan_iter_{it}.pth")
                save_checkpoint(
                    {
                        "G": G.state_dict(),
                        "D": D.state_dict(),
                        "opt_G": opt_G.state_dict(),
                        "opt_D": opt_D.state_dict(),
                        "iter": it,
                    },
                    ckpt_path,
                )

            if it >= num_iters:
                break

    pbar.close()

    # Sauvegarde finale
    ckpt_path = os.path.join(save_dir, "esrgan_final.pth")
    save_checkpoint(
        {
            "G": G.state_dict(),
            "D": D.state_dict(),
            "opt_G": opt_G.state_dict(),
            "opt_D": opt_D.state_dict(),
            "iter": it,
        },
        ckpt_path,
    )
    print(f"Entraînement ESRGAN terminé. Modèles sauvegardés dans {ckpt_path}")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--hr_dir", type=str, required=True, help="Dossier des images HR (train)")
    parser.add_argument("--psnr_ckpt", type=str, required=True, help="Checkpoint PSNR (psnr_final.pth)")
    parser.add_argument("--save_dir", type=str, default="./checkpoints_esrgan")
    parser.add_argument("--num_iters", type=int, default=300_000)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--patch_size", type=int, default=128)
    parser.add_argument("--num_workers", type=int, default=8)
    parser.add_argument("--accum_steps", type=int, default=1)
    parser.add_argument("--no_amp", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--deterministic", action="store_true")
    args = parser.parse_args()

    train_esrgan(
        hr_dir=args.hr_dir,
        psnr_ckpt=args.psnr_ckpt,
        save_dir=args.save_dir,
        num_iters=args.num_iters,
        batch_size=args.batch_size,
        patch_size=args.patch_size,
        num_workers=args.num_workers,
        accum_steps=args.accum_steps,
        amp=not args.no_amp,
        seed=args.seed,
        deterministic=args.deterministic,
    )
