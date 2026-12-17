"""
src/utils.py
------------
Utilitaires d'entrainement :
  - set_seed          : reproductibilite
  - ImagePool         : historique d'images generees pour stabiliser D
  - get_scheduler     : lr constant puis decroissance lineaire vers 0
  - save/load_checkpoint : reprendre un entrainement interrompu
  - save_generator    : poids du seul generateur photo->peinture (pour l'inference)
  - save_samples      : grille d'images pour suivre visuellement l'entrainement
"""

import random
from pathlib import Path

import numpy as np
import torch
from torch.optim import lr_scheduler
from torchvision.utils import save_image


def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


class ImagePool:
    """
    Garde les `pool_size` dernieres images fausses. Quand on entraine D, on lui
    montre soit l'image toute fraiche, soit (1 fois sur 2) une ancienne image du pool.
    Cela empeche D d'oublier les erreurs passees et limite les oscillations (papier,
    Shrivastava et al.). pool_size = 0 desactive le mecanisme.
    """

    def __init__(self, pool_size=50):
        self.pool_size = pool_size
        self.images = []

    def query(self, images):
        if self.pool_size == 0:
            return images
        out = []
        for img in images.detach():
            img = img.unsqueeze(0)
            if len(self.images) < self.pool_size:
                self.images.append(img)
                out.append(img)
            elif random.random() < 0.5:
                idx = random.randint(0, self.pool_size - 1)
                old = self.images[idx].clone()
                self.images[idx] = img
                out.append(old)
            else:
                out.append(img)
        return torch.cat(out, dim=0)


def get_scheduler(optimizer, n_epochs=100, n_epochs_decay=100):
    """lr constant pendant n_epochs, puis decroit lineairement vers 0 sur n_epochs_decay."""

    def lambda_rule(epoch):
        return 1.0 - max(0, epoch - n_epochs) / float(n_epochs_decay + 1)

    return lr_scheduler.LambdaLR(optimizer, lr_lambda=lambda_rule)


def save_checkpoint(path, epoch, models, optimizers, schedulers, scaler=None):
    """models / optimizers / schedulers : dicts {nom: objet}."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    state = {
        "epoch": epoch,
        "models": {k: m.state_dict() for k, m in models.items()},
        "optimizers": {k: o.state_dict() for k, o in optimizers.items()},
        "schedulers": {k: s.state_dict() for k, s in schedulers.items()},
    }
    if scaler is not None:
        state["scaler"] = scaler.state_dict()
    torch.save(state, path)


def load_checkpoint(path, models, optimizers=None, schedulers=None, scaler=None, device="cpu"):
    """Recharge un checkpoint et retourne le numero d'epoch deja effectue."""
    state = torch.load(path, map_location=device)
    for k, m in models.items():
        m.load_state_dict(state["models"][k])
    if optimizers:
        for k, o in optimizers.items():
            o.load_state_dict(state["optimizers"][k])
    if schedulers:
        for k, s in schedulers.items():
            s.load_state_dict(state["schedulers"][k])
    if scaler is not None and "scaler" in state:
        scaler.load_state_dict(state["scaler"])
    return state["epoch"]


def save_generator(path, generator):
    """Poids du generateur seul : leger, suffisant pour l'inference et la demo."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(generator.state_dict(), path)


def denorm(x):
    """[-1, 1] -> [0, 1] pour sauvegarder / afficher."""
    return (x.clamp(-1, 1) + 1) / 2


def save_samples(path, real_A, fake_B, rec_A, real_B, fake_A, rec_B):
    """
    Une grille 2 lignes :
      ligne 1 : peinture reelle | fausse photo | peinture reconstruite
      ligne 2 : photo reelle    | fausse peinture | photo reconstruite
    On regarde surtout 'photo reelle | fausse peinture' : c'est le resultat final.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    grid = torch.cat([real_A[:1], fake_B[:1], rec_A[:1], real_B[:1], fake_A[:1], rec_B[:1]], dim=0)
    save_image(denorm(grid), path, nrow=3)


if __name__ == "__main__":
    # Test : python -m src.utils
    pool = ImagePool(pool_size=3)
    for i in range(6):
        out = pool.query(torch.full((1, 3, 4, 4), float(i)))
    print(f"Taille du pool apres 6 images : {len(pool.images)} (attendu 3)")

    net = torch.nn.Linear(1, 1)
    opt = torch.optim.Adam(net.parameters(), lr=1.0)
    sched = get_scheduler(opt, n_epochs=2, n_epochs_decay=2)
    lrs = []
    for _ in range(6):
        lrs.append(round(opt.param_groups[0]["lr"], 2))
        opt.step()
        sched.step()
    print(f"lr par epoch : {lrs}  (constant puis decroissant)")
