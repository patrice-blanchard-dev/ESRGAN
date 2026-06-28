from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import argparse

import torch
import torchvision.transforms as T
from PIL import Image

from models.generator_esrgan import ESRGANGenerator

IMAGE_EXTENSIONS = {".bmp", ".jpeg", ".jpg", ".png", ".tif", ".tiff", ".webp"}


def load_generator(ckpt_path: str | Path, device: torch.device) -> ESRGANGenerator:
    """Charge un générateur ESRGAN depuis les formats de checkpoint du projet."""
    generator = ESRGANGenerator().to(device)
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    state = ckpt.get("G", ckpt.get("model", ckpt))
    generator.load_state_dict(state)
    generator.eval()
    return generator


@torch.no_grad()
def run_inference(lr_dir: str | Path, ckpt_path: str | Path, out_dir: str | Path, device: str = "cuda") -> None:
    """Génère les images SR pour toutes les images LR d'un dossier."""
    selected_device = torch.device(device if torch.cuda.is_available() else "cpu")
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    generator = load_generator(ckpt_path, selected_device)
    transform = T.ToTensor()

    lr_paths = sorted(
        path for path in Path(lr_dir).iterdir() if path.suffix.lower() in IMAGE_EXTENSIONS
    )
    print(f"[INFO] {len(lr_paths)} images LR trouvées")

    for path in lr_paths:
        img = Image.open(path).convert("RGB")
        lr = transform(img).unsqueeze(0).to(selected_device)
        sr = generator(lr).clamp(0, 1)
        T.ToPILImage()(sr.squeeze(0).cpu()).save(out_dir / path.name)

    print(f"[OK] Résultats sauvegardés dans {out_dir}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Lance l'inférence ESRGAN sur un dossier d'images LR.")
    parser.add_argument("--lr_dir", required=True, help="Dossier contenant les images LR.")
    parser.add_argument("--ckpt", required=True, help="Checkpoint du générateur.")
    parser.add_argument("--out_dir", required=True, help="Dossier de sortie des images SR.")
    parser.add_argument("--device", default="cuda", help="Device demandé, par exemple 'cuda' ou 'cpu'.")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run_inference(args.lr_dir, args.ckpt, args.out_dir, device=args.device)
