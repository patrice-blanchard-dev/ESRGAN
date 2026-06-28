from pathlib import Path
from typing import Any

import torch
import torchvision.utils as vutils


def save_checkpoint(state: dict[str, Any], filename: str | Path) -> None:
    """Sauvegarde un checkpoint en créant le dossier parent si nécessaire."""
    filename = Path(filename)
    filename.parent.mkdir(parents=True, exist_ok=True)
    torch.save(state, filename)


def load_checkpoint(
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer | None,
    filename: str | Path,
    device: torch.device | str,
) -> int:
    """Charge un checkpoint standard et renvoie l'itération de reprise."""
    ckpt = torch.load(filename, map_location=device)
    model.load_state_dict(ckpt["model"])
    if optimizer is not None and "optimizer" in ckpt:
        optimizer.load_state_dict(ckpt["optimizer"])
    return int(ckpt.get("iter", 0))


def save_tensor_image(tensor: torch.Tensor, filename: str | Path, nrow: int = 1) -> None:
    """Sauvegarde un batch de tensors sous forme d'image ou de grille."""
    filename = Path(filename)
    filename.parent.mkdir(parents=True, exist_ok=True)
    vutils.save_image(tensor, filename, nrow=nrow, normalize=True, value_range=(-1, 1))
