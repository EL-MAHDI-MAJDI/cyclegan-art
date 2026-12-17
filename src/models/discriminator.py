"""
src/models/discriminator.py
---------------------------
Discriminateur PatchGAN 70x70.

Au lieu de donner UN score "vrai/faux" pour toute l'image, il sort une grille
30x30 de scores : chaque case juge un carre de 70x70 pixels de l'image.
Avantages : moins de parametres, travaille sur la texture/le style local
(exactement ce qu'on veut pour un style de peinture), marche sur toute taille d'image.

Architecture : C64 - C128 - C256 - C512 - conv finale (1 canal)
    Ck = conv 4x4 + InstanceNorm + LeakyReLU(0.2)   (pas de norm sur C64)
"""

import torch
import torch.nn as nn

from src.models.init_weights import init_weights


class PatchDiscriminator(nn.Module):
    def __init__(self, in_channels=3, ndf=64):
        super().__init__()

        self.model = nn.Sequential(
            # C64 : 256 -> 128 (pas de normalisation sur la 1re couche)
            nn.Conv2d(in_channels, ndf, kernel_size=4, stride=2, padding=1),
            nn.LeakyReLU(0.2, True),
            # C128 : 128 -> 64
            nn.Conv2d(ndf, ndf * 2, kernel_size=4, stride=2, padding=1),
            nn.InstanceNorm2d(ndf * 2),
            nn.LeakyReLU(0.2, True),
            # C256 : 64 -> 32
            nn.Conv2d(ndf * 2, ndf * 4, kernel_size=4, stride=2, padding=1),
            nn.InstanceNorm2d(ndf * 4),
            nn.LeakyReLU(0.2, True),
            # C512 : 32 -> 31 (stride 1)
            nn.Conv2d(ndf * 4, ndf * 8, kernel_size=4, stride=1, padding=1),
            nn.InstanceNorm2d(ndf * 8),
            nn.LeakyReLU(0.2, True),
            # Sortie : 31 -> 30, un score par patch (pas de sigmoid : on utilise LSGAN)
            nn.Conv2d(ndf * 8, 1, kernel_size=4, stride=1, padding=1),
        )
        init_weights(self)

    def forward(self, x):
        return self.model(x)


if __name__ == "__main__":
    # Test : python -m src.models.discriminator
    D = PatchDiscriminator()
    n_params = sum(p.numel() for p in D.parameters())
    x = torch.randn(1, 3, 256, 256)
    y = D(x)
    print(f"Entree : {tuple(x.shape)}")
    print(f"Sortie : {tuple(y.shape)}  (attendu (1, 1, 30, 30))")
    print(f"Parametres : {n_params / 1e6:.2f} M")
