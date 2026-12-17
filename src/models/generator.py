"""
src/models/generator.py
-----------------------
Generateur ResNet de CycleGAN (9 blocs residuels pour des images 256x256).

Architecture (notation du papier) :
    c7s1-64, d128, d256, R256 x9, u128, u64, c7s1-3

    c7s1-k : conv 7x7, stride 1, k filtres  (+ InstanceNorm + ReLU)
    dk     : conv 3x3, stride 2, k filtres  -> divise la taille par 2
    Rk     : bloc residuel a k filtres
    uk     : conv transposee 3x3, stride 2  -> multiplie la taille par 2

Idee : on COMPRESSE l'image (encodeur), on TRANSFORME le style avec les blocs
residuels (la partie "peinture"), puis on RECONSTRUIT l'image (decodeur).
"""

import torch
import torch.nn as nn

from src.models.init_weights import init_weights


class ResnetBlock(nn.Module):
    """x -> x + F(x) : le bloc apprend seulement la modification a apporter."""

    def __init__(self, dim):
        super().__init__()
        self.block = nn.Sequential(
            nn.ReflectionPad2d(1),                 # evite les artefacts de bord
            nn.Conv2d(dim, dim, kernel_size=3),
            nn.InstanceNorm2d(dim),
            nn.ReLU(True),
            nn.ReflectionPad2d(1),
            nn.Conv2d(dim, dim, kernel_size=3),
            nn.InstanceNorm2d(dim),
        )

    def forward(self, x):
        return x + self.block(x)


class ResnetGenerator(nn.Module):
    def __init__(self, in_channels=3, out_channels=3, ngf=64, n_blocks=9):
        super().__init__()

        # c7s1-64 : 256x256x3 -> 256x256x64
        layers = [
            nn.ReflectionPad2d(3),
            nn.Conv2d(in_channels, ngf, kernel_size=7),
            nn.InstanceNorm2d(ngf),
            nn.ReLU(True),
        ]

        # Encodeur : d128 puis d256  (256 -> 128 -> 64 de resolution)
        for i in range(2):
            mult = 2 ** i
            layers += [
                nn.Conv2d(ngf * mult, ngf * mult * 2, kernel_size=3, stride=2, padding=1),
                nn.InstanceNorm2d(ngf * mult * 2),
                nn.ReLU(True),
            ]

        # Transformation : 9 blocs residuels a 256 filtres, resolution 64x64
        mult = 4
        for _ in range(n_blocks):
            layers.append(ResnetBlock(ngf * mult))

        # Decodeur : u128 puis u64  (64 -> 128 -> 256 de resolution)
        for i in range(2):
            mult = 2 ** (2 - i)
            layers += [
                nn.ConvTranspose2d(
                    ngf * mult, ngf * mult // 2,
                    kernel_size=3, stride=2, padding=1, output_padding=1,
                ),
                nn.InstanceNorm2d(ngf * mult // 2),
                nn.ReLU(True),
            ]

        # c7s1-3 : retour a 3 canaux, Tanh -> valeurs dans [-1, 1]
        layers += [
            nn.ReflectionPad2d(3),
            nn.Conv2d(ngf, out_channels, kernel_size=7),
            nn.Tanh(),
        ]

        self.model = nn.Sequential(*layers)
        init_weights(self)

    def forward(self, x):
        return self.model(x)


if __name__ == "__main__":
    # Test : python -m src.models.generator
    G = ResnetGenerator()
    n_params = sum(p.numel() for p in G.parameters())
    x = torch.randn(1, 3, 256, 256)
    y = G(x)
    print(f"Entree : {tuple(x.shape)}")
    print(f"Sortie : {tuple(y.shape)}  (attendu (1, 3, 256, 256))")
    print(f"Plage sortie : [{y.min():.2f}, {y.max():.2f}]  (Tanh -> dans [-1, 1])")
    print(f"Parametres : {n_params / 1e6:.2f} M")
