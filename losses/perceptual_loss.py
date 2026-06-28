import torch
import torch.nn as nn
import torchvision.models as models


class VGGFeatureExtractorBeforeAct(nn.Module):
    """Extrait les features VGG19 avant la ReLU cible.

    ESRGAN compare les activations avant ReLU afin de conserver davantage
    d'information de texture que les features post-activation classiques.
    """

    _LAYER_TO_SLICE = {
        "relu2_2": 8,
        "relu5_4": 35,
    }

    def __init__(self, layer_name: str = "relu5_4", use_input_norm: bool = True) -> None:
        super().__init__()
        if layer_name not in self._LAYER_TO_SLICE:
            supported = ", ".join(sorted(self._LAYER_TO_SLICE))
            raise ValueError(f"layer_name non supporté: {layer_name!r}. Choisir parmi: {supported}.")

        vgg19 = models.vgg19(weights=models.VGG19_Weights.IMAGENET1K_V1)
        slice_index = self._LAYER_TO_SLICE[layer_name]
        self.features = nn.Sequential(*list(vgg19.features.children())[:slice_index])

        for parameter in self.features.parameters():
            parameter.requires_grad = False
        self.features.eval()

        self.use_input_norm = use_input_norm
        if use_input_norm:
            self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
            self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.use_input_norm:
            x = (x - self.mean) / self.std
        return self.features(x)


class PerceptualLoss(nn.Module):
    """Perte perceptuelle L1 entre features VGG19 de l'image SR et HR."""

    def __init__(self, layer_name: str = "relu5_4") -> None:
        super().__init__()
        self.vgg = VGGFeatureExtractorBeforeAct(layer_name=layer_name)
        self.criterion = nn.L1Loss()

    def forward(self, sr: torch.Tensor, hr: torch.Tensor) -> torch.Tensor:
        sr_features = self.vgg(sr)
        with torch.no_grad():
            hr_features = self.vgg(hr)
        return self.criterion(sr_features, hr_features)
