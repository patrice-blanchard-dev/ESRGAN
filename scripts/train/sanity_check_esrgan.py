from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import os
from glob import glob

import torch
from torch.utils.data import DataLoader

from data.datasets import SRDatasetX4
from models.generator_esrgan import ESRGANGenerator
from models.discriminator_ragan import DiscriminatorVGG128


def count_images(root):
    exts = ("*.png", "*.jpg", "*.jpeg", "*.bmp", "*.webp")
    files = []
    for e in exts:
        files += glob(os.path.join(root, "**", e), recursive=True)
    return sorted(files)


@torch.no_grad()
def main(hr_dir, patch_size=128, batch_size=4, scale=4, num_images=None, num_workers=0):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print(f"[INFO] hr_dir = {hr_dir}")
    if not os.path.isdir(hr_dir):
        raise FileNotFoundError(f"Le dossier n'existe pas : {hr_dir}")

    found = count_images(hr_dir)
    print(f"[INFO] Images trouvées (glob) : {len(found)}")
    if len(found) == 0:
        raise RuntimeError("Aucune image trouvée dans hr_dir.")

    ds = SRDatasetX4(hr_dir=hr_dir, patch_size=patch_size, scale=scale)
    if num_images is not None:
        if num_images < 1:
            raise ValueError("num_images doit etre >= 1.")
        ds.hr_paths = ds.hr_paths[:num_images]
    print(f"[INFO] len(SRDatasetX4) = {len(ds)}")
    if len(ds) == 0:
        raise RuntimeError("SRDatasetX4 est vide (bug dataset).")

    dl = DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=device.type == "cuda"
    )

    # Models
    G = ESRGANGenerator().to(device).eval()
    D = DiscriminatorVGG128(use_bn=True).to(device)

    # Batch
    lr_img, hr_img = next(iter(dl))
    lr_img = lr_img.to(device)
    hr_img = hr_img.to(device)

    print("\n--- SHAPES ---")
    print("LR batch:", tuple(lr_img.shape))   # [B,3,32,32]
    print("HR batch:", tuple(hr_img.shape))   # [B,3,128,128]

    sr_img = G(lr_img).clamp(0, 1)
    print("SR batch:", tuple(sr_img.shape))   # [B,3,128,128]

    print("\nMean |SR - HR|:", (sr_img - hr_img).abs().mean().item())

    # ---------------------------------------------------
    # TEST 1 : Discriminateur en mode TRAIN (IMPORTANT)
    # ---------------------------------------------------
    D.train()
    real_logits_train = D(hr_img)
    fake_logits_train = D(sr_img)

    print("\n--- D.train() ---")
    real_train_std = real_logits_train.std(unbiased=False).item()
    fake_train_std = fake_logits_train.std(unbiased=False).item()
    print("D(real) std:", real_train_std)
    print("D(fake) std:", fake_train_std)

    # ---------------------------------------------------
    # TEST 2 : Discriminateur en mode EVAL (BN figé)
    # ---------------------------------------------------
    D.eval()
    real_logits_eval = D(hr_img)
    fake_logits_eval = D(sr_img)

    print("\n--- D.eval() ---")
    real_eval_std = real_logits_eval.std(unbiased=False).item()
    fake_eval_std = fake_logits_eval.std(unbiased=False).item()
    print("D(real) std:", real_eval_std)
    print("D(fake) std:", fake_eval_std)

    # ---------------------------------------------------
    # Diagnostics
    # ---------------------------------------------------
    trainable = sum(p.requires_grad for p in D.parameters())
    total = sum(1 for _ in D.parameters())
    print(f"\nTrainable params D: {trainable} / {total}")

    if real_logits_train.numel() < 2:
        print(
            "\n[INFO] Diagnostic de variance ignore: batch_size trop petit.\n"
            "Utiliser batch_size >= 2 pour tester si D discrimine en mode train()."
        )
    elif real_train_std == 0:
        print(
            "\n[ERROR] D renvoie une constante même en train().\n"
            "→ problème d'architecture ou d'initialisation."
        )
    else:
        print(
            "\n[OK] D discrimine en mode train().\n"
            "Le comportement constant en eval() est NORMAL avec BatchNorm non entraîné."
        )

    print("\n✅ Sanity check ESRGAN terminé.")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--hr_dir", required=True)
    parser.add_argument("--patch_size", type=int, default=128)
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--scale", type=int, default=4)
    parser.add_argument("--num_images", type=int, default=None)
    parser.add_argument("--num_workers", type=int, default=0)
    args = parser.parse_args()

    main(
        hr_dir=args.hr_dir,
        patch_size=args.patch_size,
        batch_size=args.batch_size,
        scale=args.scale,
        num_images=args.num_images,
        num_workers=args.num_workers,
    )
