import random
from pathlib import Path

import torch
from PIL import Image
from torch.utils.data import Dataset
import torchvision.transforms.functional as TF

IMAGE_EXTENSIONS = {".bmp", ".jpeg", ".jpg", ".png", ".tif", ".tiff", ".webp"}


class SRDatasetX4(Dataset):
    """Dataset PyTorch pour la super-résolution simple image.

    Les images HR sont lues depuis ``hr_dir``. À chaque itération, le dataset
    extrait un patch HR aléatoire, génère son équivalent LR par downsampling
    bicubique et applique les mêmes augmentations géométriques aux deux images.
    Cela reproduit le protocole ESRGAN x4 tout en évitant de stocker les images
    LR d'entraînement sur disque.
    """

    def __init__(self, hr_dir: str | Path, patch_size: int = 128, scale: int = 4) -> None:
        super().__init__()
        if patch_size <= 0:
            raise ValueError("patch_size doit être strictement positif.")
        if scale <= 0:
            raise ValueError("scale doit être strictement positif.")
        if patch_size % scale != 0:
            raise ValueError("patch_size doit être divisible par scale.")

        hr_dir = Path(hr_dir)
        if not hr_dir.is_dir():
            raise FileNotFoundError(f"Dossier HR introuvable: {hr_dir}")

        self.hr_paths = sorted(
            path for path in hr_dir.iterdir() if path.suffix.lower() in IMAGE_EXTENSIONS
        )
        if not self.hr_paths:
            raise FileNotFoundError(f"Aucune image compatible trouvée dans: {hr_dir}")

        self.patch_size = patch_size
        self.scale = scale

    def __len__(self) -> int:
        return len(self.hr_paths)

    def _random_crop(self, img_hr: Image.Image) -> Image.Image:
        """Extrait un patch HR carré, en agrandissant les petites images si besoin."""
        w, h = img_hr.size
        ps = self.patch_size
        if w < ps or h < ps:
            img_hr = img_hr.resize((max(ps, w), max(ps, h)), Image.BICUBIC)
            w, h = img_hr.size

        x = random.randint(0, w - ps)
        y = random.randint(0, h - ps)
        return img_hr.crop((x, y, x + ps, y + ps))

    def _downsample_lr(self, img_hr: Image.Image) -> Image.Image:
        """Génère l'image LR en bicubique PIL, choix documenté dans le README."""
        w, h = img_hr.size
        return img_hr.resize((w // self.scale, h // self.scale), Image.BICUBIC)

    def _augment(self, img_lr: Image.Image, img_hr: Image.Image) -> tuple[Image.Image, Image.Image]:
        """Applique les mêmes augmentations aux images LR et HR."""
        if random.random() < 0.5:
            img_lr = TF.hflip(img_lr)
            img_hr = TF.hflip(img_hr)

        k = random.randint(0, 3)
        if k > 0:
            img_lr = TF.rotate(img_lr, 90 * k)
            img_hr = TF.rotate(img_hr, 90 * k)
        return img_lr, img_hr

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        hr_path = self.hr_paths[idx]
        img_hr = Image.open(hr_path).convert("RGB")
        img_hr = self._random_crop(img_hr)
        img_lr = self._downsample_lr(img_hr)
        img_lr, img_hr = self._augment(img_lr, img_hr)

        return TF.to_tensor(img_lr), TF.to_tensor(img_hr)
