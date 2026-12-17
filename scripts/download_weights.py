"""
scripts/download_weights.py
---------------------------
Telecharge les generateurs pre-entraines (photo -> peinture) depuis une Release GitHub
et les place dans checkpoints/<style>/G_B2A_latest.pth.

Usage (depuis la racine du projet) :
    python scripts/download_weights.py --repo VOTRE_COMPTE/cyclegan-art
    python scripts/download_weights.py --repo VOTRE_COMPTE/cyclegan-art --tag v1.0 --styles monet vangogh

Les fichiers attendus dans la Release sont nommes : monet_G_B2A.pth, vangogh_G_B2A.pth,
cezanne_G_B2A.pth, ukiyoe_G_B2A.pth
"""

import argparse
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
STYLES = ["monet", "vangogh", "cezanne", "ukiyoe"]


def progress(block_num, block_size, total_size):
    if total_size > 0:
        done = min(block_num * block_size, total_size)
        print(f"\r  {100 * done / total_size:5.1f}% ({done / 1e6:.0f}/{total_size / 1e6:.0f} Mo)", end="")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--repo", required=True, help="compte/depot, ex. monpseudo/cyclegan-art")
    p.add_argument("--tag", default="v1.0", help="tag de la Release")
    p.add_argument("--styles", nargs="*", default=STYLES, choices=STYLES)
    args = p.parse_args()

    for style in args.styles:
        target = ROOT / "checkpoints" / style / "G_B2A_latest.pth"
        if target.exists():
            print(f"[{style}] deja present, on saute.")
            continue
        url = f"https://github.com/{args.repo}/releases/download/{args.tag}/{style}_G_B2A.pth"
        target.parent.mkdir(parents=True, exist_ok=True)
        print(f"[{style}] {url}")
        try:
            urllib.request.urlretrieve(url, target, progress)
            print(f"\n[{style}] ok -> {target}")
        except urllib.error.HTTPError as e:
            target.unlink(missing_ok=True)
            print(f"\n[{style}] echec ({e.code}) : verifier --repo, --tag et le nom du fichier dans la Release.")


if __name__ == "__main__":
    main()
