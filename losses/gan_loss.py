import torch
import torch.nn as nn


class RelativisticAverageGANLoss(nn.Module):
    """Relativistic average GAN loss (RaGAN) avec BCEWithLogitsLoss.

    On suppose que le discriminateur renvoie des logits C(x), sans sigmoid. Les
    logits relativistes comparent chaque score à la moyenne du mini-batch opposé:
    ``D_ra(real) = C(real) - E[C(fake)]`` et inversement pour les images générées.
    """

    def __init__(self) -> None:
        super().__init__()
        self.bce = nn.BCEWithLogitsLoss()

    def d_loss(self, real_logits: torch.Tensor, fake_logits: torch.Tensor) -> torch.Tensor:
        """Calcule la perte RaGAN du discriminateur."""
        mean_fake = torch.mean(fake_logits)
        mean_real = torch.mean(real_logits)

        d_real = real_logits - mean_fake
        d_fake = fake_logits - mean_real

        loss_real = self.bce(d_real, torch.ones_like(real_logits))
        loss_fake = self.bce(d_fake, torch.zeros_like(fake_logits))
        return loss_real + loss_fake

    def g_loss(self, real_logits: torch.Tensor, fake_logits: torch.Tensor) -> torch.Tensor:
        """Calcule la perte RaGAN du générateur avec labels inversés."""
        mean_fake = torch.mean(fake_logits)
        mean_real = torch.mean(real_logits)

        d_real = real_logits - mean_fake
        d_fake = fake_logits - mean_real

        loss_real = self.bce(d_real, torch.zeros_like(real_logits))
        loss_fake = self.bce(d_fake, torch.ones_like(fake_logits))
        return loss_real + loss_fake
