from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import os
import argparse
import torch
import numpy as np
from PIL import Image
import matplotlib.pyplot as plt

from models.generator_esrgan import ESRGANGenerator


# --------------------------------------------------
# Utils image
# --------------------------------------------------

def load_image_as_tensor(img_path):
    """
    Charge une image RGB et retourne un tensor [3,H,W] en [0,1]
    """
    img = Image.open(img_path).convert("RGB")
    img = np.array(img).astype(np.float32) / 255.0
    img = torch.from_numpy(img).permute(2, 0, 1)
    return img


def tensor_to_image(t):
    """
    Tensor [3,H,W] en [0,1] → PIL Image
    """
    t = t.clamp(0, 1)
    img = (t.permute(1, 2, 0).numpy() * 255.0).astype(np.uint8)
    return Image.fromarray(img)


@torch.no_grad()
def load_sr(model, ckpt_path, lr_tensor, device):
    """
    Charge un checkpoint PSNR ou ESRGAN et génère SR
    """
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False )

    if "model" in ckpt:
        model.load_state_dict(ckpt["model"])   # PSNR
    elif "G" in ckpt:
        model.load_state_dict(ckpt["G"])       # ESRGAN
    else:
        raise KeyError(
            f"Checkpoint invalide : clés trouvées {list(ckpt.keys())}"
        )

    model.eval()
    lr_tensor = lr_tensor.unsqueeze(0).to(device)
    sr = model(lr_tensor)
    return sr.squeeze(0).cpu()


# --------------------------------------------------
# Main
# --------------------------------------------------

def main(lr_img_path, psnr_ckpt, esrgan_ckpt, out_path):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Charger image LR
    lr_tensor = load_image_as_tensor(lr_img_path)
    lr_img = tensor_to_image(lr_tensor)

    # Bicubic baseline
    bicubic = lr_img.resize(
        (lr_img.width * 4, lr_img.height * 4),
        Image.BICUBIC
    )

    # Modèles
    G_psnr = ESRGANGenerator().to(device)
    G_esrgan = ESRGANGenerator().to(device)

    # Super-résolution
    sr_psnr = load_sr(G_psnr, psnr_ckpt, lr_tensor, device)
    sr_esrgan = load_sr(G_esrgan, esrgan_ckpt, lr_tensor, device)

    img_psnr = tensor_to_image(sr_psnr)
    img_esrgan = tensor_to_image(sr_esrgan)

    # --------------------------------------------------
    # Plot comparaison
    # --------------------------------------------------
    fig, axes = plt.subplots(1, 4, figsize=(18, 6))

    axes[0].imshow(lr_img)
    axes[0].set_title("LR input")
    axes[0].axis("off")

    axes[1].imshow(bicubic)
    axes[1].set_title("Bicubic ×4")
    axes[1].axis("off")

    axes[2].imshow(img_psnr)
    axes[2].set_title("PSNR model")
    axes[2].axis("off")

    axes[3].imshow(img_esrgan)
    axes[3].set_title("ESRGAN")
    axes[3].axis("off")

    dirname = os.path.dirname(out_path)
    if dirname:
        os.makedirs(dirname, exist_ok=True)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()

    print(f"[OK] Comparaison sauvegardée → {out_path}")


# --------------------------------------------------
# CLI
# --------------------------------------------------

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--lr_img", type=str, required=True,
                        help="Image LR (ex: 0817x4.png)")
    parser.add_argument("--psnr_ckpt", type=str, required=True,
                        help="Checkpoint PSNR")
    parser.add_argument("--esrgan_ckpt", type=str, required=True,
                        help="Checkpoint ESRGAN")
    parser.add_argument("--out", type=str, required=True,
                        help="Image de sortie")

    args = parser.parse_args()
    main(args.lr_img, args.psnr_ckpt, args.esrgan_ckpt, args.out)
