"""
src/test.py
-----------
Applique le generateur photo -> peinture a toutes les photos de testB
et sauvegarde les resultats + une grille d'apercu.

    python -m src.test --style monet
    python -m src.test --style monet --num 50 --grid_n 6
    python -m src.test --style monet --weights checkpoints/monet/G_B2A_epoch_50.pth
    python -m src.test --style monet --device cpu          # pendant un entrainement GPU

Sorties :
    outputs/results/<style>/images/<photo>_<style>.png   une image par photo
    outputs/results/<style>/grid.png                     apercu Input | Style
"""

import argparse
import random
import time
from pathlib import Path

from PIL import Image
from tqdm import tqdm

from src.compare import list_photos, make_grid
from src.infer import PROJECT_ROOT, STYLES, default_weights, get_device, load_generator, translate


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--style", required=True, choices=list(STYLES))
    p.add_argument("--weights", default=None, help="sinon G_B2A_latest.pth du style")
    p.add_argument("--num", type=int, default=None, help="limiter le nombre de photos (defaut : toutes)")
    p.add_argument("--size", type=int, default=256)
    p.add_argument("--grid_n", type=int, default=4, help="nombre de lignes de la grille d'apercu")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="auto")
    args = p.parse_args()

    device = get_device(args.device)
    weights = Path(args.weights) if args.weights else default_weights(args.style)
    if not weights.exists():
        raise SystemExit(f"Poids introuvables : {weights}")

    test_dir = PROJECT_ROOT / "data" / f"{args.style}2photo" / "testB"
    if not test_dir.is_dir():
        raise SystemExit(f"Dossier introuvable : {test_dir} (lance data/download.py)")
    files = list_photos(test_dir)
    if args.num:
        files = files[: args.num]

    out_dir = PROJECT_ROOT / "outputs" / "results" / args.style
    img_dir = out_dir / "images"
    img_dir.mkdir(parents=True, exist_ok=True)

    G = load_generator(weights, device)
    print(f"Poids : {weights.name} | {len(files)} photos | device : {device}")

    t0 = time.time()
    for f in tqdm(files, desc=args.style):
        out = translate(Image.open(f).convert("RGB"), G, device, size=args.size)
        out.save(img_dir / f"{f.stem}_{args.style}.png")
    print(f"Images : {img_dir}  ({time.time() - t0:.0f} s)")

    sample = random.Random(args.seed).sample(files, min(args.grid_n, len(files)))
    grid = make_grid([Image.open(f) for f in sample], {STYLES[args.style]: G}, device, size=args.size)
    grid.save(out_dir / "grid.png")
    print(f"Grille : {out_dir / 'grid.png'}")


if __name__ == "__main__":
    main()
