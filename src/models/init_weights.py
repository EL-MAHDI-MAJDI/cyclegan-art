"""
src/models/init_weights.py
--------------------------
Initialisation des poids comme dans le papier CycleGAN :
les couches de convolution sont initialisees avec une loi normale N(0, 0.02).
Une bonne initialisation stabilise le debut de l'entrainement GAN.
"""

import torch.nn as nn


def init_weights(net, std=0.02):
    def init_fn(m):
        if isinstance(m, (nn.Conv2d, nn.ConvTranspose2d)):
            nn.init.normal_(m.weight, 0.0, std)
            if m.bias is not None:
                nn.init.constant_(m.bias, 0.0)

    net.apply(init_fn)
    return net
