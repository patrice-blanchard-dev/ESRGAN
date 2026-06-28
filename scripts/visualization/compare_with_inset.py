from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import os
import argparse
import torch
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image

from models.generator_esrgan import ESRGANGenerator


# -------------------------
# Utils image (autonomes)
# -------------------------
def image_to_tensor(img: Image.Image) -> torch.Tensor:
    """PIL RGB -> Tensor [1,3,H,W] in [0,1]"""
    arr = np.array(img).astype(np.float32) / 255.0
    t = torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0)
    return t


def tensor_to_uint8_rgb(t: torch.Tensor) -> np.ndarray:
    """Tensor [1,3,H,W] -> uint8 RGB [H,W,3]"""
    t = t.squeeze(0).clamp(0, 1)
    arr = t.permute(1, 2, 0).detach().cpu().numpy()
    return (arr * 255.0).round().astype(np.uint8)


# -------------------------
# Load SR from checkpoint
# -------------------------
@torch.no_grad()
def load_sr(model, ckpt_path: str, lr: torch.Tensor, device: str) -> torch.Tensor:
    state = torch.load(ckpt_path, map_location=device, weights_only= False)

    # PSNR ckpt: {"model": state_dict, ...}
    if isinstance(state, dict) and "model" in state:
        model.load_state_dict(state["model"])
    # ESRGAN ckpt: {"G": state_dict, ...}
    elif isinstance(state, dict) and "G" in state:
        model.load_state_dict(state["G"])
    else:
        raise KeyError(f"Checkpoint inconnu: clés={list(state.keys()) if isinstance(state, dict) else type(state)}")

    model.eval().to(device)
    sr = model(lr.to(device))
    return sr


# -------------------------
# Inset helper
# -------------------------

def add_inset(ax, img_rgb_uint8, x, y, size,
              inset_loc=(0.62, 0.55, 0.35, 0.35),
              edge_lw=2):

    axins = ax.inset_axes(inset_loc)
    axins.imshow(img_rgb_uint8)
    axins.set_xlim(x, x + size)
    axins.set_ylim(y + size, y)
    axins.set_xticks([])
    axins.set_yticks([])

    ax.indicate_inset_zoom(axins, edgecolor="black", linewidth=edge_lw)

# -------------------------
# Main
# -------------------------
def main(args):
    device = "cuda" if torch.cuda.is_available() else "cpu"

    # Charger LR
    lr_img = Image.open(args.lr_img).convert("RGB")
    lr_tensor = image_to_tensor(lr_img)

    # Bicubic ×4 (baseline)
    bicubic_img = lr_img.resize((lr_img.width * args.scale, lr_img.height * args.scale), Image.BICUBIC)
    bicubic_rgb = np.array(bicubic_img).astype(np.uint8)

    # SR PSNR / ESRGAN
    G_psnr = ESRGANGenerator()
    G_esrgan = ESRGANGenerator()

    sr_psnr = load_sr(G_psnr, args.psnr_ckpt, lr_tensor, device)
    sr_esrgan = load_sr(G_esrgan, args.esrgan_ckpt, lr_tensor, device)

    psnr_rgb = tensor_to_uint8_rgb(sr_psnr)
    esrgan_rgb = tensor_to_uint8_rgb(sr_esrgan)

    # Coordonnées de zoom
    # Si l'utilisateur ne donne rien, on centre automatiquement.
    H, W, _ = esrgan_rgb.shape
    if args.x is None or args.y is None:
        x = W // 2 - args.crop // 2
        y = H // 2 - args.crop // 2
    else:
        x, y = args.x, args.y
    crop = min(args.crop, W, H)
    x = max(0, min(x, W - crop))
    y = max(0, min(y, H - crop))

    # Plot publication-ready
    fig, axes = plt.subplots(1, 4, figsize=(20, 6))

    # LR (petit) : pas d'inset ici (car pas même taille)
    axes[0].imshow(np.array(lr_img))
    axes[0].set_title("LR input")
    axes[0].axis("off")

    axes[1].imshow(bicubic_rgb)
    axes[1].set_title(f"Bicubic ×{args.scale}")
    axes[1].axis("off")
    add_inset(axes[1], bicubic_rgb, x, y, crop)

    axes[2].imshow(psnr_rgb)
    axes[2].set_title("PSNR model")
    axes[2].axis("off")
    add_inset(axes[2], psnr_rgb, x, y, crop)

    axes[3].imshow(esrgan_rgb)
    axes[3].set_title("ESRGAN")
    axes[3].axis("off")
    add_inset(axes[3], esrgan_rgb, x, y, crop)

    dirname = os.path.dirname(args.out)
    if dirname:
        os.makedirs(dirname, exist_ok=True)
    plt.tight_layout()

    # Export PNG
    plt.savefig(args.out, dpi=args.dpi, bbox_inches="tight")
    print(f"[OK] Figure PNG sauvegardée → {args.out}")

    # Export PDF optionnel (très utile pour mémoire)
    if args.out_pdf:
        out_pdf = args.out_pdf
        dirname = os.path.dirname(out_pdf)
        if dirname:
            os.makedirs(dirname, exist_ok=True)
        plt.savefig(out_pdf, dpi=args.dpi, bbox_inches="tight")
        print(f"[OK] Figure PDF sauvegardée → {out_pdf}")

    plt.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--lr_img", required=True, help="Image LR (ex: 0817x4.png)")
    parser.add_argument("--psnr_ckpt", required=True, help="Checkpoint PSNR (clé 'model')")
    parser.add_argument("--esrgan_ckpt", required=True, help="Checkpoint ESRGAN (clé 'G')")
    parser.add_argument("--out", required=True, help="Sortie PNG (ex: comparisons/inset.png)")
    parser.add_argument("--out_pdf", default=None, help="Sortie PDF (ex: comparisons/inset.pdf)")

    parser.add_argument("--scale", type=int, default=4, help="Facteur d'upscale (×4)")
    parser.add_argument("--crop", type=int, default=128, help="Taille du zoom (pixels SR)")
    parser.add_argument("--x", type=int, default=None, help="Coord x (SR) du coin haut-gauche du crop")
    parser.add_argument("--y", type=int, default=None, help="Coord y (SR) du coin haut-gauche du crop")
    parser.add_argument("--dpi", type=int, default=300, help="DPI export (300 recommandé)")

    main(parser.parse_args())
