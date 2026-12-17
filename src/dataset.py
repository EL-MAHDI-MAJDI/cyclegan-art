"""
src/dataset.py
--------------
Dataset NON APPARIE pour CycleGAN.

  domaine A = peintures (trainA / testA)
  domaine B = photos    (trainB / testB)

A chaque iteration, on prend une peinture et une photo SANS aucun lien entre
elles : c'est ce qui rend CycleGAN possible sans paires d'images.

Verification rapide (depuis la racine du projet) :
    python -m src.dataset
"""

import random
from pathlib import Path

from PIL import Image
from torch.utils.data import DataLoader, Dataset
import torchvision.transforms as T

IMG_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def list_images(folder):
    """Retourne la liste triee des images d'un dossier."""
    folder = Path(folder)
    if not folder.is_dir():
        raise FileNotFoundError(f"Dossier introuvable : {folder}")
    paths = sorted(p for p in folder.iterdir() if p.suffix.lower() in IMG_EXTENSIONS)
    if not paths:
        raise FileNotFoundError(f"Aucune image dans : {folder}")
    return paths


def build_transform(load_size=286, crop_size=256, train=True):
    """
    Train : resize 286 -> random crop 256 -> flip horizontal (data augmentation)
    Test  : resize direct 256 (pas d'aleatoire)
    Dans les deux cas : normalisation dans [-1, 1] (car le generateur finit par Tanh).
    """
    bicubic = T.InterpolationMode.BICUBIC
    if train:
        ops = [
            T.Resize((load_size, load_size), bicubic),
            T.RandomCrop(crop_size),
            T.RandomHorizontalFlip(),
        ]
    else:
        ops = [T.Resize((crop_size, crop_size), bicubic)]
    ops += [T.ToTensor(), T.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))]
    return T.Compose(ops)


class UnalignedDataset(Dataset):
    def __init__(self, root, phase="train", load_size=286, crop_size=256, epoch_size=None):
        """
        root       : ex. data/monet2photo
        phase      : "train" ou "test"
        epoch_size : nb d'iterations par epoch. Par defaut max(len(A), len(B))
                     comme dans le papier. Pour Monet : 1072 peintures vs 6287 photos,
                     donc on peut mettre 1072 pour des epochs ~6x plus courtes.
        """
        root = Path(root)
        self.train = phase == "train"
        self.paths_A = list_images(root / f"{phase}A")
        self.paths_B = list_images(root / f"{phase}B")
        self.size = epoch_size or max(len(self.paths_A), len(self.paths_B))
        self.transform = build_transform(load_size, crop_size, self.train)

    def __len__(self):
        return self.size

    def _load(self, path):
        # convert("RGB") : certaines images du dataset sont en niveaux de gris
        return self.transform(Image.open(path).convert("RGB"))

    def __getitem__(self, idx):
        path_A = self.paths_A[idx % len(self.paths_A)]
        if self.train:
            # photo tiree au hasard : evite d'associer toujours les memes paires
            path_B = random.choice(self.paths_B)
        else:
            path_B = self.paths_B[idx % len(self.paths_B)]
        return {
            "A": self._load(path_A),
            "B": self._load(path_B),
            "path_A": str(path_A),
            "path_B": str(path_B),
        }


def create_dataloader(cfg, phase="train"):
    """Construit le DataLoader a partir du dict de config YAML."""
    train = phase == "train"
    dataset = UnalignedDataset(
        root=cfg["dataroot"],
        phase=phase,
        load_size=cfg.get("load_size", 286),
        crop_size=cfg.get("crop_size", 256),
        epoch_size=cfg.get("epoch_size") if train else None,
    )
    workers = cfg.get("num_workers", 2)
    return DataLoader(
        dataset,
        batch_size=cfg.get("batch_size", 1) if train else 1,
        shuffle=train,
        num_workers=workers,
        pin_memory=True,
        persistent_workers=workers > 0,
        drop_last=train,
    )


if __name__ == "__main__":
    # Petit controle visuel : python -m src.dataset
    import yaml
    from torchvision.utils import save_image

    with open("configs/monet.yaml", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    ds = UnalignedDataset(cfg["dataroot"], "train", cfg["load_size"], cfg["crop_size"])
    print(f"Peintures (A) : {len(ds.paths_A)}")
    print(f"Photos    (B) : {len(ds.paths_B)}")
    print(f"Iterations par epoch : {len(ds)}")

    sample = ds[0]
    print(f"Forme tenseur : {tuple(sample['A'].shape)}")
    print(f"Plage valeurs : [{sample['A'].min():.2f}, {sample['A'].max():.2f}]  (attendu ~[-1, 1])")

    out_dir = Path(cfg["sample_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    batch = [ds[i]["A"] for i in range(4)] + [ds[i]["B"] for i in range(4)]
    import torch
    grid = (torch.stack(batch) + 1) / 2  # [-1,1] -> [0,1]
    save_image(grid, out_dir / "dataset_check.png", nrow=4)
    print(f"Image de controle : {out_dir / 'dataset_check.png'}")
    print("Ligne 1 = peintures Monet, ligne 2 = photos.")
