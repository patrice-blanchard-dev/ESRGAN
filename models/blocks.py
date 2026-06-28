import torch
import torch.nn as nn


class ConvBlock(nn.Module):
    """Convolution 2D suivie optionnellement d'une LeakyReLU.

    ESRGAN retire les BatchNorm du générateur afin d'éviter des artefacts et de
    réduire l'empreinte mémoire. Ce bloc garde donc volontairement la structure
    minimale conv + activation.
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int = 3,
        stride: int = 1,
        padding: int = 1,
        bias: bool = True,
        activation: bool = True,
    ) -> None:
        super().__init__()
        layers: list[nn.Module] = [
            nn.Conv2d(in_channels, out_channels, kernel_size, stride, padding, bias=bias)
        ]
        if activation:
            layers.append(nn.LeakyReLU(negative_slope=0.2, inplace=True))
        self.block = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class ResidualDenseBlock5C(nn.Module):
    """Residual Dense Block ESRGAN à cinq convolutions.

    Chaque convolution reçoit la concaténation des sorties précédentes. La
    dernière revient au nombre de canaux initial, puis la contribution dense est
    atténuée par ``res_scale`` avant d'être ajoutée à l'entrée.
    """

    def __init__(self, channels: int, growth_channels: int = 32, res_scale: float = 0.2) -> None:
        super().__init__()
        self.res_scale = res_scale

        self.conv1 = ConvBlock(channels, growth_channels, activation=True)
        self.conv2 = ConvBlock(channels + growth_channels, growth_channels, activation=True)
        self.conv3 = ConvBlock(channels + 2 * growth_channels, growth_channels, activation=True)
        self.conv4 = ConvBlock(channels + 3 * growth_channels, growth_channels, activation=True)
        self.conv5 = ConvBlock(channels + 4 * growth_channels, channels, activation=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x1 = self.conv1(x)
        x2 = self.conv2(torch.cat((x, x1), dim=1))
        x3 = self.conv3(torch.cat((x, x1, x2), dim=1))
        x4 = self.conv4(torch.cat((x, x1, x2, x3), dim=1))
        x5 = self.conv5(torch.cat((x, x1, x2, x3, x4), dim=1))
        return x + x5 * self.res_scale


class RRDB(nn.Module):
    """Residual-in-Residual Dense Block décrit dans l'article ESRGAN."""

    def __init__(
        self,
        channels: int,
        growth_channels: int = 32,
        num_layers: int = 5,
        res_scale: float = 0.2,
    ) -> None:
        super().__init__()
        if num_layers != 5:
            raise ValueError("ESRGAN RRDB uses exactly 5 convolutions per dense block.")
        self.res_scale = res_scale

        self.db1 = ResidualDenseBlock5C(channels, growth_channels, res_scale)
        self.db2 = ResidualDenseBlock5C(channels, growth_channels, res_scale)
        self.db3 = ResidualDenseBlock5C(channels, growth_channels, res_scale)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.db1(x)
        out = self.db2(out)
        out = self.db3(out)
        return x + out * self.res_scale


def initialize_weights(module: nn.Module, scale: float = 0.1) -> None:
    """Initialise les convolutions avec une variance réduite.

    Les réseaux résiduels très profonds d'ESRGAN sont plus stables lorsque les
    poids initiaux sont atténués. On applique donc Kaiming normal puis un facteur
    multiplicatif, comme dans l'implémentation de référence.
    """

    for layer in module.modules():
        if isinstance(layer, nn.Conv2d):
            nn.init.kaiming_normal_(layer.weight, a=0.2, mode="fan_in", nonlinearity="leaky_relu")
            layer.weight.data *= scale
            if layer.bias is not None:
                layer.bias.data.zero_()
