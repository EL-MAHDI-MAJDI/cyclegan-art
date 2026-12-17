# Telecharge et decompresse les datasets CycleGAN.
# Usage : python data/download.py monet | vangogh | cezanne | ukiyoe | all

import sys
import urllib.request
import zipfile
from pathlib import Path

BASE_URL = "https://efrosgans.eecs.berkeley.edu/cyclegan/datasets/"
DATASETS = {
    "monet": "monet2photo",
    "vangogh": "vangogh2photo",
    "cezanne": "cezanne2photo",
    "ukiyoe": "ukiyoe2photo",
}
DATA_DIR = Path(__file__).resolve().parent


def _progress(block_num, block_size, total_size):
    done = block_num * block_size
    if total_size > 0:
        pct = min(100, done * 100 / total_size)
        print(f"\r  {pct:5.1f}% ({done / 1e6:.0f}/{total_size / 1e6:.0f} Mo)", end="")


def download(style):
    name = DATASETS[style]
    target = DATA_DIR / name
    if (target / "trainA").exists() and any((target / "trainA").iterdir()):
        print(f"[{style}] deja present, on saute.")
        return
    zip_path = DATA_DIR / f"{name}.zip"
    if not zip_path.exists():
        print(f"[{style}] telechargement de {name}.zip ...")
        urllib.request.urlretrieve(BASE_URL + name + ".zip", zip_path, _progress)
        print()
    print(f"[{style}] extraction ...")
    with zipfile.ZipFile(zip_path) as z:
        z.extractall(DATA_DIR)
    zip_path.unlink()
    print(f"[{style}] termine -> {target}")


if __name__ == "__main__":
    if len(sys.argv) < 2 or (sys.argv[1] != "all" and sys.argv[1] not in DATASETS):
        print("Usage : python data/download.py [monet|vangogh|cezanne|ukiyoe|all]")
        sys.exit(1)
    styles = list(DATASETS) if sys.argv[1] == "all" else [sys.argv[1]]
    for s in styles:
        download(s)
