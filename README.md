# De la photo à la peinture : CycleGAN from scratch

![Python](https://img.shields.io/badge/python-3.10-blue) ![PyTorch](https://img.shields.io/badge/PyTorch-2.5-ee4c2c) ![Gradio](https://img.shields.io/badge/demo-Gradio-orange)

Implémentation de **CycleGAN** (Zhu et al., ICCV 2017) en PyTorch, entraînée **sans images appariées** pour transformer une photo de paysage en tableau de **Monet**, **Van Gogh**, **Cézanne** ou **Ukiyo-e**.

![Comparaison des quatre styles](outputs/results/comparison.png)

*De gauche à droite : photo d'entrée, puis Monet, Van Gogh, Cézanne, Ukiyo-e. Les quatre modèles ont été entraînés par mes soins avec le même code.*

---

## Objectif

Comprendre et implémenter CycleGAN de bout en bout, puis entraîner un modèle capable de reproduire la figure du [projet original](https://junyanz.github.io/CycleGAN/) : transformer une photo en peinture dans le style de plusieurs artistes, et présenter le résultat dans une application interactive.

Ce dépôt contient tout le pipeline : téléchargement des données, dataset, modèles, losses, entraînement, évaluation, inférence, grilles de comparaison et démo Gradio.

## Table des matières

1. [Résultats](#résultats)
2. [L'idée de CycleGAN](#lidée-de-cyclegan)
3. [Architecture](#architecture)
4. [Structure du projet](#structure-du-projet)
5. [Installation](#installation)
6. [Utilisation](#utilisation)
7. [Notebooks](#notebooks)
8. [Choix d'implémentation](#choix-dimplémentation)
9. [Limites observées](#limites-observées)
10. [Pistes d'amélioration](#pistes-damélioration)
11. [Références et crédits](#références-et-crédits)

---

## Résultats

Chaque modèle a été entraîné pendant **100 epochs** (50 à learning rate constant, puis 50 de décroissance linéaire vers 0).

| Style | Peintures d'entraînement | `epoch_size` | Durée par epoch |
|---|---|---|---|
| Monet | 1072 | 1072 | ≈ 3,5 min |
| Van Gogh | 400 | 800 | ≈ 2,6 min |
| Cézanne | 525 | 1050 | à compléter |
| Ukiyo-e | 562 | 1124 | à compléter |

*Mesures sur une NVIDIA RTX 3060 Laptop (6 Go), précision mixte, batch 1.*

### Progression pendant l'entraînement

Le modèle converge : les rendus des epochs 80, 90 et 100 sont très proches, alors que l'epoch 50 (learning rate encore élevé) garde des couleurs parasites.

![Progression Van Gogh](outputs/results/progress_vangogh.png)

> Les grilles sont générées avec `python -m src.compare` (voir [Utilisation](#utilisation)).

---

## L'idée de CycleGAN

Pour apprendre « photo → peinture » classiquement, il faudrait des paires (une photo et la peinture correspondante). Elles n'existent pas. CycleGAN n'utilise que **deux collections d'images sans lien entre elles** :

- **Domaine A** : des peintures (ex. 1072 Monet)
- **Domaine B** : des photos de paysages

On entraîne **deux générateurs** et **deux discriminateurs** :

| Réseau | Rôle |
|---|---|
| `G_B2A` | photo → peinture (le modèle final) |
| `G_A2B` | peinture → photo (sert à la cohérence cyclique) |
| `D_A` | distingue vraies peintures et fausses peintures |
| `D_B` | distingue vraies photos et fausses photos |

```
photo ──G_B2A──▶ fausse peinture ──G_A2B──▶ photo reconstruite  ≈  photo
```

Si on peut « revenir » à la photo de départ, c'est que le contenu (formes, objets, structure) a été conservé. Seul le style a changé.

### Les trois losses

**1. Adversariale (LSGAN)** : moindres carrés au lieu de la cross-entropy, plus stable. Le discriminateur vise 1 pour le vrai et 0 pour le faux, le générateur vise 1 pour ses images.

**2. Cohérence cyclique (L1), λ = 10** : force le contenu à être préservé.

```
L_cycle = λ · ( ‖G_A2B(G_B2A(b)) − b‖₁ + ‖G_B2A(G_A2B(a)) − a‖₁ )
```

**3. Identité (L1), λ = 5** : donner une vraie peinture à `G_B2A` doit la laisser inchangée, ce qui aide à conserver les couleurs.

```
L_identity = λ_idt · ( ‖G_B2A(a) − a‖₁ + ‖G_A2B(b) − b‖₁ )
```

La loss totale des générateurs est la somme des deux termes adversariaux, de `L_cycle` et de `L_identity`. Les discriminateurs sont entraînés avec une loss moyennée (facteur 0,5) sur vrai et faux.

---

## Architecture

**Générateur : ResNet à 9 blocs** (≈ 11,4 M de paramètres)

```
c7s1-64 → d128 → d256 → 9 × R256 → u128 → u64 → c7s1-3 → Tanh
```

- Encodeur : 2 convolutions de stride 2 (256 → 64 pixels de résolution)
- 9 blocs résiduels (`x + F(x)`) qui modifient le style en gardant la structure
- Décodeur : 2 convolutions transposées, puis sortie à 3 canaux dans [-1, 1]
- `ReflectionPad` (pas d'artefacts de bord) et `InstanceNorm` (adaptée au batch de 1)

**Discriminateur : PatchGAN 70×70** (≈ 2,8 M de paramètres)

Au lieu d'un seul score par image, il produit une **grille 30×30** : chaque case juge un carré de 70×70 pixels. Il se concentre ainsi sur la texture locale, exactement ce qui distingue un coup de pinceau d'un rendu photographique.

### Hyperparamètres

| Paramètre | Valeur |
|---|---|
| Taille des images | 286 → random crop 256 + flip |
| Batch size | 1 |
| Optimiseur | Adam (lr 2e-4, β1 = 0,5, β2 = 0,999) |
| Epochs | 50 + 50 (décroissance linéaire) |
| λ cycle / λ identity | 10 / 5 |
| Image pool | 50 |
| Précision mixte (AMP) | oui |

---

## Structure du projet

```
cyclegan-art/
├── configs/                 # un YAML par style (monet, vangogh, cezanne, ukiyoe)
├── data/
│   └── download.py          # télécharge et dézippe les datasets
├── src/
│   ├── dataset.py           # dataset non apparié + transformations
│   ├── models/
│   │   ├── generator.py     # générateur ResNet
│   │   ├── discriminator.py # PatchGAN 70x70
│   │   └── init_weights.py
│   ├── losses.py            # LSGAN, cycle, identity
│   ├── utils.py             # ImagePool, scheduler, checkpoints
│   ├── train.py             # boucle d'entraînement
│   ├── test.py              # inférence sur tout le jeu de test
│   ├── infer.py             # appliquer un modèle à une photo ou un dossier
│   └── compare.py           # grilles de comparaison et de progression
├── app/
│   └── demo.py              # démo Gradio
├── scripts/
│   └── download_weights.py  # télécharge les poids depuis la Release GitHub
├── notebooks/
│   ├── 01_explore_data.ipynb
│   ├── 02_understand_architecture.ipynb
│   └── 03_results_comparison.ipynb
├── checkpoints/             # poids (non versionnés, voir Releases)
├── outputs/
│   └── results/             # grilles de comparaison (versionnées)
├── requirements.txt
└── README.md
```

---

## Installation

Testé sous Windows 10/11 avec Python 3.10 et une GPU NVIDIA.

```powershell
git clone https://github.com/VOTRE_COMPTE/cyclegan-art.git
cd cyclegan-art

python -m venv .venv
.venv\Scripts\activate

# PyTorch avec CUDA (adapter la version à votre driver)
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
pip install -r requirements.txt
```

Vérifier la GPU :

```powershell
python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```

---

## Utilisation

Toutes les commandes se lancent depuis la racine du projet.

### 1. Télécharger les données

```powershell
python data/download.py monet       # ou vangogh, cezanne, ukiyoe
python data/download.py all
```

Les datasets viennent de [Berkeley](https://efrosgans.eecs.berkeley.edu/cyclegan/datasets/) et ne sont pas redistribués ici.

### 2. Entraîner

```powershell
python -m src.train --config configs/monet.yaml --n_epochs 50 --n_epochs_decay 50
```

- `--resume` reprend depuis `checkpoints/<style>/latest.pth` après une interruption.
- Test rapide : `--epoch_size 100 --n_epochs 1 --n_epochs_decay 1`.
- Suivi des courbes : `tensorboard --logdir outputs/logs`.
- Des images d'échantillons sont enregistrées dans `outputs/samples/<style>/`.

### 3. Évaluer sur le jeu de test

```powershell
python -m src.test --style monet
```

Les images sont enregistrées dans `outputs/results/monet/images/`, avec un aperçu `grid.png`.

### 4. Transformer ses propres photos

```powershell
python -m src.infer --style vangogh --input ma_photo.jpg --output resultat.png
python -m src.infer --style monet --input dossier_photos --output dossier_sortie
```

Options utiles : `--size 512` (plus grande résolution), `--weights <fichier.pth>` (un snapshot précis), `--device cpu`.

### 5. Grilles de comparaison

```powershell
# Input | Monet | Van Gogh | Cézanne | Ukiyo-e
python -m src.compare --num 4 --seed 3

# Progression d'un style au fil de l'entraînement
python -m src.compare --progress vangogh --epochs 50 80 90 100
```

### 6. Démo interactive

```powershell
python app/demo.py            # --share pour un lien public temporaire
```

<!-- ![Démo](docs/demo_studio.png) -->

Onglets : **Studio** (intensité du style, avant/après, téléchargement), **Webcam live**, **Vidéo**, **Tous les styles**, **Résultats** et **Objectif & méthode**.

### Poids pré-entraînés

Les générateurs entraînés (≈ 45 Mo par style) sont publiés dans les [Releases](../../releases) du dépôt, pas dans le code.
Pour les récupérer et les placer dans `checkpoints/<style>/G_B2A_latest.pth` :

```powershell
python scripts/download_weights.py --repo VOTRE_COMPTE/cyclegan-art
```

L'inférence (`src.infer`, `src.test`, `src.compare`) et la démo fonctionnent ensuite sans réentraîner.
Les checkpoints d'entraînement complets (`latest.pth`, plusieurs centaines de Mo avec les optimiseurs) ne sont pas publiés.

---

## Notebooks

| Notebook | Contenu | Prérequis |
|---|---|---|
| `01_explore_data` | Taille et équilibre des datasets, statistiques de couleur, prétraitement, dataset non apparié, calcul de `epoch_size` | datasets dans `data/` |
| `02_understand_architecture` | Générateur et discriminateur couche par couche, champ réceptif 70×70, cartes d'activation, losses mesurées, image pool | poids pour les sections 4 à 6 |
| `03_results_comparison` | Grille des 4 styles, progression par epoch, cohérence cyclique, courbes d'entraînement, cas limites | poids ; checkpoints complets et logs pour certaines sections |

Les cellules qui exigent des fichiers absents (checkpoints complets, logs TensorBoard, snapshots par epoch) affichent un message au lieu de planter.
Lancer avec `jupyter lab` depuis la racine du projet, noyau `.venv`.

---

## Choix d'implémentation

- **Epochs plus courtes** : par défaut, une epoch parcourt les 6287 photos, soit ≈ 20 min par epoch sur ma machine. J'ai ajouté un paramètre `epoch_size` pour fixer le nombre d'itérations par epoch (≈ 1 à 2 passages sur les peintures), ce qui garde un entraînement de quelques heures par style.
- **Précision mixte (AMP)** : économise de la VRAM et accélère l'entraînement sur une carte de 6 Go.
- **Image pool** : le discriminateur voit parfois d'anciennes fausses images, ce qui stabilise l'entraînement.
- **Reprise d'entraînement** : un checkpoint complet (modèles, optimiseurs, schedulers) est écrit à chaque epoch.
- **Poids du générateur seul** : `G_B2A_latest.pth` suffit pour l'inférence et la démo.

---

## Limites observées

- **Les signatures et filigranes sont recopiés** comme des textures.
- **Les scènes rares dans les peintures** donnent des résultats étranges : couchers de soleil (blocs rouges chez Cézanne, hachures chez Ukiyo-e) et brumes grises (couleurs vives chez Van Gogh).
- **Une bordure blanche** autour de la photo devient un cadre ondulé.
- **Pas de cohérence temporelle** : en vidéo, chaque image est traitée seule, d'où un léger scintillement.
- **Pas de métrique officielle** : l'évaluation est surtout visuelle.

## Pistes d'amélioration

- Calculer un score **FID** par style (avec prudence : les jeux de test sont petits).
- Entraîner 200 epochs comme dans le papier, pour affiner les détails.
- Essayer d'autres types de normalisation ou un générateur à upsampling par interpolation (moins d'artefacts en damier).
- Ajouter une cohérence temporelle pour la vidéo.
- Nettoyer les photos d'entraînement contenant du texte ou des filigranes.

---

## Références et crédits

- J.-Y. Zhu, T. Park, P. Isola, A. A. Efros. *Unpaired Image-to-Image Translation using Cycle-Consistent Adversarial Networks.* ICCV 2017. [arXiv:1703.10593](https://arxiv.org/abs/1703.10593) · [page du projet](https://junyanz.github.io/CycleGAN/)
- Implémentation de référence des auteurs : [pytorch-CycleGAN-and-pix2pix](https://github.com/junyanz/pytorch-CycleGAN-and-pix2pix)
- X. Mao et al. *Least Squares Generative Adversarial Networks.* ICCV 2017 (LSGAN)
- A. Shrivastava et al. *Learning from Simulated and Unsupervised Images through Adversarial Training.* CVPR 2017 (image pool)
- Datasets : collections `monet2photo`, `vangogh2photo`, `cezanne2photo`, `ukiyoe2photo` de l'équipe de Berkeley.

*Projet réalisé dans le cadre du cours Advanced AI (Semestre 3).*
