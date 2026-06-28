from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import argparse

import torch
from PIL import Image
import torchvision.transforms.functional as TF

from models.generator_esrgan import ESRGANGenerator


def load_generator(
    ckpt_path: str | Path,
    device: str = "cuda",
    weights_only: bool = False,
) -> tuple[ESRGANGenerator, torch.device]:
    """Charge un générateur depuis un checkpoint PSNR, ESRGAN ou interpolé."""
    device = torch.device(device if torch.cuda.is_available() else "cpu")
    generator = ESRGANGenerator().to(device)
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=weights_only)
    state_dict = ckpt.get("model", ckpt.get("G", ckpt))
    generator.load_state_dict(state_dict)
    generator.eval()
    return generator, device


def upscale_image(
    generator: ESRGANGenerator,
    device: torch.device,
    img_path: str | Path,
    save_path: str | Path,
) -> None:
    """Applique le générateur x4 à une image LR et écrit l'image SR."""
    img = Image.open(img_path).convert("RGB")
    lr = TF.to_tensor(img).unsqueeze(0).to(device)

    with torch.no_grad():
        sr = generator(lr).clamp(0.0, 1.0)

    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    TF.to_pil_image(sr.squeeze(0).cpu()).save(save_path)
    print(f"Image SR sauvegardée dans {save_path}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Upscale une image LR avec un générateur ESRGAN.")
    parser.add_argument(
        "--ckpt",
        required=True,
        help="Checkpoint du générateur (PSNR, ESRGAN ou interpolé).",
    )
    parser.add_argument("--input", required=True, help="Image LR en entrée.")
    parser.add_argument("--output", required=True, help="Chemin de sortie pour l'image SR.")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    generator, selected_device = load_generator(args.ckpt)
    upscale_image(generator, selected_device, args.input, args.output)
