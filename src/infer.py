"""
src/infer.py
------------
Appliquer un generateur entraine (photo -> peinture) a une photo ou un dossier.

Exemples (depuis la racine du projet) :
    python -m src.infer --style monet --input ma_photo.jpg --output out.png
    python -m src.infer --style monet --input dossier_photos --output dossier_sortie
    python -m src.infer --style monet --input ma_photo.jpg --output out.png --size 512
    python -m src.infer --weights checkpoints/monet/G_B2A_epoch_10.pth --input ma_photo.jpg --output out.png

Pendant qu'un entrainement tourne sur le GPU, ajouter --device cpu.
"""

import argparse
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from src.models.generator import ResnetGenerator

PROJECT_ROOT = Path(__file__).resolve().parents[1]
CKPT_ROOT = PROJECT_ROOT / "checkpoints"

STYLES = {
    "monet": "Monet",
    "vangogh": "Van Gogh",
    "cezanne": "Cézanne",
    "ukiyoe": "Ukiyo-e",
}
IMG_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def default_weights(style):
    return CKPT_ROOT / style / "G_B2A_latest.pth"


def available_styles():
    """Styles dont les poids existent deja."""
    return [s for s in STYLES if default_weights(s).exists()]


def get_device(name="auto"):
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(name)


def load_generator(weights, device):
    G = ResnetGenerator()
    state = torch.load(weights, map_location=device, weights_only=True)
    G.load_state_dict(state)
    return G.to(device).eval()


def preprocess(img, size=256, max_side=1024):
    """
    Redimensionne en gardant le ratio : petit cote = `size`, grand cote plafonne a `max_side`.
    Les dimensions sont arrondies au multiple de 4 (le generateur divise 2 fois par 2).
    Retourne un tenseur (1, 3, H, W) dans [-1, 1].
    """
    img = img.convert("RGB")
    w, h = img.size
    scale = size / min(w, h)
    new_w, new_h = w * scale, h * scale
    if max(new_w, new_h) > max_side:
        shrink = max_side / max(new_w, new_h)
        new_w, new_h = new_w * shrink, new_h * shrink
    new_w = max(4, int(round(new_w / 4)) * 4)
    new_h = max(4, int(round(new_h / 4)) * 4)
    img = img.resize((new_w, new_h), Image.BICUBIC)
    arr = np.asarray(img, dtype=np.float32) / 127.5 - 1.0
    return torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0)


def postprocess(tensor):
    arr = ((tensor.squeeze(0).clamp(-1, 1) + 1) * 127.5).round().byte()
    return Image.fromarray(arr.permute(1, 2, 0).cpu().numpy())


@torch.no_grad()
def translate(img, G, device, size=256):
    x = preprocess(img, size).to(device)
    return postprocess(G(x))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--style", choices=list(STYLES), default="monet")
    p.add_argument("--weights", default=None, help="fichier .pth (sinon G_B2A_latest du style)")
    p.add_argument("--input", required=True, help="une image ou un dossier")
    p.add_argument("--output", required=True, help="fichier ou dossier de sortie")
    p.add_argument("--size", type=int, default=256, help="petit cote de l'image (256 = taille d'entrainement)")
    p.add_argument("--device", default="auto", help="auto | cuda | cpu")
    args = p.parse_args()

    device = get_device(args.device)
    weights = Path(args.weights) if args.weights else default_weights(args.style)
    if not weights.exists():
        raise SystemExit(f"Poids introuvables : {weights}")
    G = load_generator(weights, device)
    print(f"Poids : {weights} | device : {device}")

    src, dst = Path(args.input), Path(args.output)
    if src.is_dir():
        dst.mkdir(parents=True, exist_ok=True)
        files = sorted(f for f in src.iterdir() if f.suffix.lower() in IMG_EXTENSIONS)
        for f in files:
            translate(Image.open(f), G, device, args.size).save(dst / f"{f.stem}_{args.style}.png")
            print(f"  {f.name} -> OK")
        print(f"{len(files)} image(s) dans {dst}")
    else:
        dst.parent.mkdir(parents=True, exist_ok=True)
        translate(Image.open(src), G, device, args.size).save(dst)
        print(f"Sauvegarde : {dst}")


if __name__ == "__main__":
    main()
