from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import argparse
import torch
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image

from models.generator_esrgan import ESRGANGenerator


# -------------------------
# Utils locaux (robustes)
# -------------------------
def image_to_tensor(img: Image.Image):
    """PIL RGB -> Tensor [1,3,H,W] in [0,1]"""
    arr = np.array(img).astype(np.float32) / 255.0
    tensor = torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0)
    return tensor


def tensor_to_image(t: torch.Tensor):
    """Tensor [1,3,H,W] -> numpy RGB [H,W,3] uint8"""
    t = t.squeeze(0).clamp(0, 1)
    arr = t.permute(1, 2, 0).cpu().numpy()
    return (arr * 255.0).round().astype(np.uint8)


def center_crop(img, size):
    h, w, _ = img.shape
    y = h // 2 - size // 2
    x = w // 2 - size // 2
    return img[y:y + size, x:x + size]


@torch.no_grad()
def load_sr(model, ckpt, lr, device):
    state = torch.load(ckpt, map_location=device, weights_only=False)

    if "model" in state:       # PSNR
        model.load_state_dict(state["model"])
    elif "G" in state:         # ESRGAN
        model.load_state_dict(state["G"])
    else:
        raise KeyError("Checkpoint inconnu (ni 'model' ni 'G')")

    model.eval().to(device)
    return model(lr.to(device))


# -------------------------
# Main
# -------------------------
def main(args):
    device = "cuda" if torch.cuda.is_available() else "cpu"

    # Charger image LR
    lr_img = Image.open(args.lr_img).convert("RGB")
    lr = image_to_tensor(lr_img)

    # Modèles
    G_psnr = ESRGANGenerator()
    G_esrgan = ESRGANGenerator()

    sr_psnr = load_sr(G_psnr, args.psnr_ckpt, lr, device)
    sr_esrgan = load_sr(G_esrgan, args.esrgan_ckpt, lr, device)

    img_psnr = tensor_to_image(sr_psnr)
    img_esrgan = tensor_to_image(sr_esrgan)

    crop_psnr = center_crop(img_psnr, args.crop)
    crop_esrgan = center_crop(img_esrgan, args.crop)

    # Plot
    plt.figure(figsize=(8, 4))

    plt.subplot(1, 2, 1)
    plt.title("PSNR-oriented")
    plt.imshow(crop_psnr)
    plt.axis("off")

    plt.subplot(1, 2, 2)
    plt.title("ESRGAN")
    plt.imshow(crop_esrgan)
    plt.axis("off")

    plt.savefig(args.out, dpi=300, bbox_inches="tight")
    plt.close()

    print(f"[OK] Crop comparatif sauvegardé → {args.out}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--lr_img", required=True)
    parser.add_argument("--psnr_ckpt", required=True)
    parser.add_argument("--esrgan_ckpt", required=True)
    parser.add_argument("--crop", type=int, default=128)
    parser.add_argument("--out", required=True)
    main(parser.parse_args())

