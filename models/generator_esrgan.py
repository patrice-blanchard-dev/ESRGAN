import torch
import torch.nn as nn
import torch.nn.functional as F

from .blocks import RRDB, initialize_weights


class ESRGANGenerator(nn.Module):
    """Générateur RRDBNet x4 utilisé par ESRGAN.

    L'image LR est projetée dans un espace de features, traitée par un empilement
    de RRDB sans BatchNorm, puis agrandie deux fois par nearest-neighbor + conv.
    Les sorties sont des tensors RGB dans la même échelle que l'entrée.
    """

    def __init__(
        self,
        in_channels: int = 3,
        out_channels: int = 3,
        num_feats: int = 64,
        num_rrdb: int = 23,
        growth_channels: int = 32,
        num_layers: int = 5,
    ) -> None:
        super().__init__()

        self.conv_first = nn.Conv2d(in_channels, num_feats, kernel_size=3, stride=1, padding=1)

        self.rrdb_trunk = nn.Sequential(
            *[
                RRDB(
                    num_feats,
                    growth_channels=growth_channels,
                    num_layers=num_layers,
                    res_scale=0.2,
                )
                for _ in range(num_rrdb)
            ]
        )
        self.trunk_conv = nn.Conv2d(num_feats, num_feats, kernel_size=3, stride=1, padding=1)

        # Upsampling RRDBNet officiel: nearest + convolution, deux fois x2.
        self.conv_up1 = nn.Conv2d(num_feats, num_feats, kernel_size=3, stride=1, padding=1)
        self.conv_up2 = nn.Conv2d(num_feats, num_feats, kernel_size=3, stride=1, padding=1)

        self.conv_hr = nn.Conv2d(num_feats, num_feats, kernel_size=3, stride=1, padding=1)
        self.lrelu = nn.LeakyReLU(0.2, inplace=True)
        self.conv_last = nn.Conv2d(num_feats, out_channels, kernel_size=3, stride=1, padding=1)

        initialize_weights(self, scale=0.1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feat = self.conv_first(x)
        trunk = self.trunk_conv(self.rrdb_trunk(feat))
        feat = feat + trunk

        feat = F.interpolate(feat, scale_factor=2, mode="nearest")
        feat = self.lrelu(self.conv_up1(feat))
        feat = F.interpolate(feat, scale_factor=2, mode="nearest")
        feat = self.lrelu(self.conv_up2(feat))

        return self.conv_last(self.lrelu(self.conv_hr(feat)))
