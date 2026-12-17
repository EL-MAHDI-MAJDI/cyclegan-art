"""
src/compare.py
--------------
Cree des grilles de comparaison.

1) Grille "comme le papier" : Input | Monet | Van Gogh | Cezanne | Ukiyo-e
       python -m src.compare --num 4

2) Grille de PROGRESSION d'un style au fil de l'entrainement (tres utile pour la presentation) :
       python -m src.compare --progress monet --epochs 5 10 20 50 latest

Options utiles : --photos a.jpg b.jpg  (tes propres photos)  |  --folder dossier  |  --seed 1
                 --device cpu (pendant un entrainement GPU)

Les photos sont recadrees au carre (centre) pour avoir des cellules uniformes.
"""

import argparse
import random
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from src.infer import (
    CKPT_ROOT,
    IMG_EXTENSIONS,
    PROJECT_ROOT,
    STYLES,
    available_styles,
    default_weights,
    get_device,
    load_generator,
    translate,
)


def center_square(img):
    img = img.convert("RGB")
    w, h = img.size
    s = min(w, h)
    left, top = (w - s) // 2, (h - s) // 2
    return img.crop((left, top, left + s, top + s))


def get_font(size):
    for name in ("arial.ttf", "DejaVuSans.ttf", "Helvetica.ttc"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    try:
        return ImageFont.load_default(size=size)
    except TypeError:
        return ImageFont.load_default()


def make_grid(photos, generators, device, size=256, gap=8, sep_extra=22, margin=14):
    """
    photos     : liste d'images PIL
    generators : dict {titre de colonne: generateur}  (ordre = ordre des colonnes)
    Retourne une image PIL : une ligne par photo, colonne 0 = Input, puis un generateur par colonne.
    """
    labels = ["Input"] + list(generators)
    n_cols, n_rows = len(labels), len(photos)
    font = get_font(max(18, size // 8))
    header = int(size * 0.28)
    gap_after_input = gap + sep_extra

    def col_x(i):
        return margin if i == 0 else margin + size + gap_after_input + (i - 1) * (size + gap)

    width = col_x(n_cols - 1) + size + margin
    height = margin + header + n_rows * size + (n_rows - 1) * gap + margin
    canvas = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(canvas)

    # Titres de colonnes
    for i, label in enumerate(labels):
        box = draw.textbbox((0, 0), label, font=font)
        tw, th = box[2] - box[0], box[3] - box[1]
        draw.text((col_x(i) + (size - tw) / 2 - box[0], margin + (header - th) / 2 - box[1]),
                  label, fill="black", font=font)

    # Ligne pointillee apres la colonne Input
    x_sep = margin + size + gap_after_input // 2
    y = margin
    while y < height - margin:
        draw.line([(x_sep, y), (x_sep, min(y + 10, height - margin))], fill="black", width=3)
        y += 18

    # Images
    for r, photo in enumerate(photos):
        square = center_square(photo).resize((size, size), Image.BICUBIC)
        y0 = margin + header + r * (size + gap)
        cells = [square] + [
            translate(square, G, device, size=size).resize((size, size), Image.BICUBIC)
            for G in generators.values()
        ]
        for c, cell in enumerate(cells):
            canvas.paste(cell, (col_x(c), y0))
            draw.rectangle([col_x(c), y0, col_x(c) + size - 1, y0 + size - 1], outline="#222222", width=1)
    return canvas


def list_photos(folder):
    return sorted(p for p in Path(folder).iterdir() if p.suffix.lower() in IMG_EXTENSIONS)


def pick_photos(args):
    if args.photos:
        return [Path(p) for p in args.photos]
    folders = [Path(args.folder)] if args.folder else sorted((PROJECT_ROOT / "data").glob("*/testB"))
    for folder in folders:
        if folder.is_dir() and list_photos(folder):
            files = list_photos(folder)
            return random.Random(args.seed).sample(files, min(args.num, len(files)))
    raise SystemExit("Aucune photo trouvee : utilise --photos ou --folder.")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--photos", nargs="*", help="chemins de photos (sinon tirage dans testB)")
    p.add_argument("--folder", default=None, help="dossier de photos (par defaut data/*/testB)")
    p.add_argument("--num", type=int, default=4, help="nombre de photos tirees")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--size", type=int, default=256)
    p.add_argument("--styles", nargs="*", choices=list(STYLES), help="sous-ensemble de styles")
    p.add_argument("--progress", choices=list(STYLES), help="mode progression pour ce style")
    p.add_argument("--epochs", nargs="*", default=["10", "20", "50", "latest"],
                   help="epochs a comparer en mode --progress (ex: 5 10 20 latest)")
    p.add_argument("--device", default="auto")
    p.add_argument("--output", default=None)
    args = p.parse_args()

    device = get_device(args.device)
    generators = {}
    if args.progress:
        style_dir = CKPT_ROOT / args.progress
        for e in args.epochs:
            weights = style_dir / ("G_B2A_latest.pth" if e == "latest" else f"G_B2A_epoch_{e}.pth")
            if weights.exists():
                generators["Latest" if e == "latest" else f"Epoch {e}"] = load_generator(weights, device)
            else:
                print(f"  (ignore) {weights.name} introuvable")
        default_out = f"progress_{args.progress}.png"
    else:
        styles = args.styles or available_styles()
        for s in styles:
            if default_weights(s).exists():
                generators[STYLES[s]] = load_generator(default_weights(s), device)
            else:
                print(f"  (ignore) pas de poids pour {s}")
        default_out = "comparison.png"

    if not generators:
        raise SystemExit("Aucun modele disponible : lance d'abord un entrainement.")

    photos = pick_photos(args)
    print(f"{len(photos)} photo(s) | colonnes : Input + {', '.join(generators)} | device : {device}")
    grid = make_grid([Image.open(f) for f in photos], generators, device, size=args.size)

    out = Path(args.output) if args.output else PROJECT_ROOT / "outputs" / "results" / default_out
    out.parent.mkdir(parents=True, exist_ok=True)
    grid.save(out)
    print(f"Grille sauvegardee : {out}")


if __name__ == "__main__":
    main()
