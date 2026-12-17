"""
src/losses.py
-------------
Les 3 losses de CycleGAN :

1. GAN (LSGAN) : D doit sortir 1 sur le vrai et 0 sur le faux ; G veut que D sorte 1
                 sur ses images. Loss des moindres carres (MSE) au lieu de la
                 cross-entropy : gradients plus stables.

2. Cycle-consistency (L1) : photo -> peinture -> photo doit redonner la photo de depart.
        ||G_A2B(G_B2A(b)) - b||_1   et   ||G_B2A(G_A2B(a)) - a||_1
   C'est ce qui force le generateur a CONSERVER le contenu sans paires d'images.

3. Identity (L1) : donner une vraie peinture a G_B2A (qui fabrique des peintures)
   doit la laisser inchangee. Aide a conserver les couleurs.
        ||G_B2A(a) - a||_1   et   ||G_A2B(b) - b||_1
"""

import torch
import torch.nn as nn


class GANLoss(nn.Module):
    """LSGAN : MSE entre la sortie du discriminateur (grille 30x30) et 1.0 ou 0.0."""

    def __init__(self, real_label=1.0, fake_label=0.0):
        super().__init__()
        self.register_buffer("real_label", torch.tensor(real_label))
        self.register_buffer("fake_label", torch.tensor(fake_label))
        self.loss = nn.MSELoss()

    def forward(self, prediction, target_is_real):
        target = self.real_label if target_is_real else self.fake_label
        return self.loss(prediction, target.expand_as(prediction))


def cycle_loss(reconstructed, original, lambda_cycle=10.0):
    return lambda_cycle * nn.functional.l1_loss(reconstructed, original)


def identity_loss(identity_output, original, lambda_identity=5.0):
    return lambda_identity * nn.functional.l1_loss(identity_output, original)


if __name__ == "__main__":
    # Test : python -m src.losses
    crit = GANLoss()
    pred = torch.zeros(1, 1, 30, 30)
    print(f"D sort 0 partout -> loss 'vrai' = {crit(pred, True).item():.2f} (attendu 1.00)")
    print(f"D sort 0 partout -> loss 'faux' = {crit(pred, False).item():.2f} (attendu 0.00)")
    x = torch.randn(1, 3, 8, 8)
    print(f"cycle_loss(x, x) = {cycle_loss(x, x).item():.2f} (attendu 0.00)")
