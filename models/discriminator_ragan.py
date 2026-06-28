import torch.nn as nn
import torch


class DiscriminatorVGG128(nn.Module):
    """Discriminateur VGG pour l'entraînement relativiste ESRGAN.

    La sortie est un logit brut C(x), sans sigmoid: la fonction de perte RaGAN
    applique ensuite ``BCEWithLogitsLoss``. L'AdaptiveAvgPool rend le classifieur
    robuste à de légers changements de taille autour des patches 128x128.
    """

    def __init__(self, in_channels: int = 3, base_channels: int = 64, use_bn: bool = True) -> None:
        super().__init__()

        def block(in_c: int, out_c: int, stride: int, bn: bool) -> nn.Sequential:
            layers: list[nn.Module] = [nn.Conv2d(in_c, out_c, 3, stride, 1)]
            if bn:
                layers.append(nn.BatchNorm2d(out_c))
            layers.append(nn.LeakyReLU(0.2, inplace=True))
            return nn.Sequential(*layers)

        self.feature_extractor = nn.Sequential(
            block(in_channels, base_channels, 1, bn=False),
            block(base_channels, base_channels, 2, bn=use_bn),
            block(base_channels, base_channels * 2, 1, bn=use_bn),
            block(base_channels * 2, base_channels * 2, 2, bn=use_bn),
            block(base_channels * 2, base_channels * 4, 1, bn=use_bn),
            block(base_channels * 4, base_channels * 4, 2, bn=use_bn),
            block(base_channels * 4, base_channels * 8, 1, bn=use_bn),
            block(base_channels * 8, base_channels * 8, 2, bn=use_bn),
        )

        self.classifier = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(base_channels * 8, 100),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Linear(100, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        features = self.feature_extractor(x)
        return self.classifier(features)
