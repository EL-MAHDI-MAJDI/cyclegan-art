"""
app/demo.py
-----------
Demo Gradio du projet CycleGAN : photo -> peinture (Monet, Van Gogh, Cezanne, Ukiyo-e).

Onglets :
    Studio            photo + style + intensite, avant/apres interactif, telechargement
    Webcam live       transformation en direct de la camera
    Video             transformation d'une courte video (image par image)
    Tous les styles   la photo avec les 4 styles cote a cote
    Resultats         les grilles generees (comparison.png, progress_*.png)
    Objectif          objectif du TP, methode, donnees, limites

Lancer (depuis la racine du projet) :
    python app/demo.py
    python app/demo.py --share          # lien public temporaire
    python app/demo.py --device cpu     # pendant un entrainement GPU

Dependances en plus : pip install imageio imageio-ffmpeg   (onglet Video)
"""

import argparse
import sys
import tempfile
import threading
import time
from pathlib import Path

import gradio as gr
import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.infer import (  # noqa: E402
    PROJECT_ROOT,
    STYLES,
    available_styles,
    default_weights,
    get_device,
    load_generator,
    translate,
)

try:
    import torch

    OOM_ERRORS = (torch.cuda.OutOfMemoryError,)
except Exception:  # pragma: no cover
    OOM_ERRORS = (MemoryError,)

TITLE = "Photo vers peinture - CycleGAN"
HAS_SLIDER = hasattr(gr, "ImageSlider")
PAINTINGS = {"monet": 1072, "vangogh": 400, "cezanne": 525, "ukiyoe": 562}

DEVICE = None
LABEL_TO_KEY = {}
_cache = {}  # style -> (mtime des poids, generateur)
_lock = threading.Lock()


# --------------------------------------------------------------------------
# Modeles et traitement
# --------------------------------------------------------------------------
def get_generator(style):
    """Charge le generateur, et le recharge si le fichier de poids a ete mis a jour."""
    weights = default_weights(style)
    mtime = weights.stat().st_mtime
    with _lock:
        if style not in _cache or _cache[style][0] != mtime:
            _cache[style] = (mtime, load_generator(weights, DEVICE))
        return _cache[style][1]


def blend(original, stylized, intensity):
    """intensity en % : 0 = photo d'origine, 100 = peinture pure."""
    if intensity >= 100:
        return stylized
    base = original.convert("RGB").resize(stylized.size, Image.BICUBIC)
    return Image.blend(base, stylized, float(intensity) / 100.0)


def save_temp(img, prefix="photo2painting_"):
    f = tempfile.NamedTemporaryFile(prefix=prefix, suffix=".png", delete=False)
    f.close()
    img.save(f.name)
    return f.name


def stylize(img, style_label, size):
    try:
        return translate(img, get_generator(LABEL_TO_KEY[style_label]), DEVICE, size=int(size))
    except OOM_ERRORS:
        raise gr.Error("Pas assez de memoire GPU : baisse la resolution.")


def compare_value(original, result):
    return (original, result) if HAS_SLIDER else result


def make_compare():
    if HAS_SLIDER:
        return gr.ImageSlider(label="Avant / Après (glisse le curseur)", type="pil", interactive=False)
    return gr.Image(label="Résultat", type="pil", interactive=False)


# --------------------------------------------------------------------------
# Callbacks
# --------------------------------------------------------------------------
def studio_generate(img, style_label, size, intensity):
    if img is None:
        raise gr.Error("Charge d'abord une photo.")
    t0 = time.time()
    stylized = stylize(img, style_label, size)
    original = img.convert("RGB").resize(stylized.size, Image.BICUBIC)
    result = blend(original, stylized, intensity)
    info = f"✅ **{style_label}** · {stylized.size[0]}×{stylized.size[1]} px · {time.time() - t0:.2f} s sur `{DEVICE}`"
    return compare_value(original, result), save_temp(result), (original, stylized), info


def studio_reblend(state, intensity):
    """Change l'intensite sans relancer le modele."""
    if state is None:
        return gr.update(), gr.update()
    original, stylized = state
    result = blend(original, stylized, intensity)
    return compare_value(original, result), save_temp(result)


def live_fn(frame, style_label, intensity):
    if frame is None:
        return None
    stylized = translate(frame, get_generator(LABEL_TO_KEY[style_label]), DEVICE, size=256)
    return blend(frame, stylized, intensity)


def process_video(video, style_label, size, intensity, max_seconds, progress=gr.Progress()):
    if not video:
        raise gr.Error("Charge d'abord une vidéo.")
    try:
        import imageio.v2 as imageio
    except ImportError:
        raise gr.Error("Installe d'abord : pip install imageio imageio-ffmpeg")

    G = get_generator(LABEL_TO_KEY[style_label])
    reader = imageio.get_reader(video)
    meta = reader.get_meta_data()
    fps = meta.get("fps") or 24
    n_frames = meta.get("nframes")
    max_frames = int(fps * max_seconds)
    total = max_frames if (not n_frames or n_frames == float("inf")) else min(max_frames, int(n_frames))

    out_path = tempfile.NamedTemporaryFile(prefix="photo2painting_", suffix=".mp4", delete=False).name
    writer = imageio.get_writer(out_path, fps=fps, codec="libx264", quality=7,
                                pixelformat="yuv420p", macro_block_size=1)
    try:
        for i, frame in enumerate(reader):
            if i >= max_frames:
                break
            img = Image.fromarray(frame).convert("RGB")
            stylized = translate(img, G, DEVICE, size=int(size))
            writer.append_data(np.asarray(blend(img, stylized, intensity)))
            if i % 4 == 0:
                progress((i + 1) / max(total, 1), desc=f"Image {i + 1}/{total}")
    except OOM_ERRORS:
        raise gr.Error("Pas assez de memoire GPU : baisse la resolution.")
    finally:
        writer.close()
        reader.close()
    return out_path


def stylize_all(img, size):
    if img is None:
        raise gr.Error("Charge d'abord une photo.")
    results = [(img, "Original")]
    for style in available_styles():
        results.append((translate(img, get_generator(style), DEVICE, size=int(size)), STYLES[style]))
    return results


def example_photos(n=4):
    paths = []
    for folder in sorted((PROJECT_ROOT / "data").glob("*/testB")):
        paths += sorted(folder.glob("*.jpg"))[:n]
        if paths:
            break
    return [[str(p)] for p in paths[:n]]


# --------------------------------------------------------------------------
# Design
# --------------------------------------------------------------------------
CSS = """
.hero { background: linear-gradient(135deg, #4f46e5 0%, #9333ea 55%, #ec4899 100%);
        border-radius: 20px; padding: 30px 34px; margin-bottom: 8px; }
.hero h1, .hero p, .hero .tag { color: #ffffff !important; margin: 0; }
.hero .tag { font-size: 0.8rem; letter-spacing: .12em; text-transform: uppercase; opacity: .85; }
.hero h1 { font-size: 2.3rem; line-height: 1.15; margin: 6px 0 10px 0; }
.hero p { font-size: 1.05rem; max-width: 780px; opacity: .95; }
.hero .chips { margin-top: 16px; display: flex; flex-wrap: wrap; gap: 8px; }
.hero .chips span { background: rgba(255,255,255,.18); color: #fff; padding: 5px 12px;
                    border-radius: 999px; font-size: .85rem; }
.grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(230px, 1fr)); gap: 14px; margin: 10px 0 18px 0; }
.card { background: var(--background-fill-secondary); border: 1px solid var(--border-color-primary);
        border-radius: 16px; padding: 16px 18px; }
.card h4 { margin: 0 0 6px 0; font-size: 1.02rem; }
.card p, .card li { font-size: .93rem; margin: 0; opacity: .92; }
.card .big { font-size: 1.5rem; font-weight: 700; }
.flow { display: flex; flex-wrap: wrap; align-items: center; gap: 10px; margin: 10px 0 18px 0; }
.flow .node { background: var(--background-fill-secondary); border: 1px solid var(--border-color-primary);
              border-radius: 12px; padding: 10px 14px; font-weight: 600; }
.flow .arrow { font-size: 1.3rem; opacity: .6; }
.flow .gen { background: linear-gradient(135deg, #4f46e5, #9333ea); color: #fff; border: none; }
.section-title { font-size: 1.15rem; font-weight: 700; margin: 18px 0 4px 0; }
.footer { text-align: center; opacity: .65; font-size: .85rem; margin-top: 14px; }
"""


def hero_html():
    return """
<div class="hero">
  <div class="tag">Advanced AI · Projet GAN</div>
  <h1>De la photo à la peinture</h1>
  <p>Une implémentation de <b>CycleGAN</b> entraînée <b>sans images appariées</b> :
     le modèle apprend le style d'un peintre et l'applique à n'importe quelle photo.</p>
  <div class="chips">
    <span>Image-to-image non apparié</span><span>4 styles : Monet · Van Gogh · Cézanne · Ukiyo-e</span>
    <span>PyTorch</span><span>Entraîné sur RTX 3060 (6 Go)</span>
  </div>
</div>"""


def objective_html():
    rows = ""
    for key, label in STYLES.items():
        status = "✅ chargé" if key in LABEL_TO_KEY.values() else "—"
        rows += f"<tr><td>{label}</td><td>{PAINTINGS[key]}</td><td>{status}</td></tr>"
    return f"""
<div class="section-title">🎯 Objectif du projet</div>
<div class="card"><p>
  <b>Comprendre et implémenter CycleGAN</b> (Zhu et al., ICCV 2017) puis entraîner un modèle capable de
  transformer une photo en tableau, comme dans la figure du projet original :
  <i>Input → Monet · Van Gogh · Cézanne · Ukiyo-e</i>.
  Pas de paires « photo / peinture » : seulement deux collections d'images sans lien entre elles.
</p></div>

<div class="section-title">🔁 L'idée : la cohérence cyclique</div>
<div class="flow">
  <div class="node">Photo</div><div class="arrow">→</div><div class="node gen">G photo→peinture</div>
  <div class="arrow">→</div><div class="node">Fausse peinture</div><div class="arrow">→</div>
  <div class="node gen">G peinture→photo</div><div class="arrow">→</div><div class="node">Photo reconstruite ≈ Photo</div>
</div>
<div class="card"><p>Si on peut « revenir » à la photo de départ, c'est que le contenu (formes, objets, structure)
a été conservé : seul le style a changé.</p></div>

<div class="section-title">🧮 Les trois losses</div>
<div class="grid">
  <div class="card"><h4>Adversariale (LSGAN)</h4><p>Le discriminateur apprend à distinguer vraies et fausses peintures ;
  le générateur apprend à le tromper.</p></div>
  <div class="card"><h4>Cohérence cyclique · λ = 10</h4><p>Perte L1 entre l'image d'origine et sa reconstruction après l'aller-retour.</p></div>
  <div class="card"><h4>Identité · λ = 5</h4><p>Une vraie peinture donnée au générateur de peintures doit rester inchangée :
  préserve les couleurs.</p></div>
</div>

<div class="section-title">🏗️ Architecture et entraînement</div>
<div class="grid">
  <div class="card"><div class="big">11,4 M</div><h4>Générateur ResNet</h4><p>9 blocs résiduels, InstanceNorm, sortie Tanh. Deux générateurs.</p></div>
  <div class="card"><div class="big">2,8 M</div><h4>Discriminateur PatchGAN 70×70</h4><p>Une grille 30×30 de scores : juge la texture locale. Deux discriminateurs.</p></div>
  <div class="card"><div class="big">100</div><h4>Epochs par style</h4><p>50 à lr constant puis 50 de décroissance linéaire. Adam (2e-4), batch 1, précision mixte.</p></div>
</div>

<div class="section-title">🗂️ Données</div>
<div class="card"><table style="width:100%">
<tr><th align="left">Style</th><th align="left">Peintures d'entraînement</th><th align="left">Modèle</th></tr>{rows}
</table>
<p style="margin-top:8px">Datasets officiels CycleGAN (peintures vs photos de paysages), images 256×256.</p></div>

<div class="section-title">⚠️ Limites observées</div>
<div class="card"><ul style="margin:0; padding-left:18px">
  <li>Les signatures et filigranes de la photo sont recopiés comme des textures.</li>
  <li>Les scènes rares dans les peintures (couchers de soleil, brumes grises) donnent des résultats étranges.</li>
  <li>Une bordure blanche autour de la photo devient un cadre ondulé.</li>
  <li>En vidéo, chaque image est traitée seule : un léger scintillement est normal.</li>
</ul></div>
<p style="margin-top:10px">📄 Projet original : <a href="https://junyanz.github.io/CycleGAN/" target="_blank">junyanz.github.io/CycleGAN</a></p>
"""


def make_blocks():
    """Gradio 6 attend theme/css dans launch() ; les versions precedentes dans Blocks()."""
    theme = gr.themes.Soft(
        primary_hue="indigo",
        secondary_hue="purple",
        neutral_hue="slate",
        font=[gr.themes.GoogleFont("Inter"), "ui-sans-serif", "system-ui", "sans-serif"],
    )
    major = int(gr.__version__.split(".")[0])
    if major >= 6:
        return gr.Blocks(title=TITLE), {"theme": theme, "css": CSS}
    return gr.Blocks(title=TITLE, theme=theme, css=CSS), {}


def build_demo():
    demo, launch_kwargs = make_blocks()
    labels = list(LABEL_TO_KEY)

    with demo:
        gr.HTML(hero_html())

        with gr.Tabs():
            # ---------------- Studio ----------------
            with gr.Tab("🎨 Studio"):
                with gr.Row(equal_height=False):
                    with gr.Column(scale=4):
                        inp = gr.Image(type="pil", label="Ta photo", sources=["upload", "clipboard"])
                        style = gr.Radio(labels, value=labels[0], label="Style")
                        intensity = gr.Slider(0, 100, value=100, step=5, label="Intensité du style (%)")
                        size = gr.Slider(256, 512, value=256, step=64,
                                         label="Résolution (256 = taille d'entraînement)")
                        btn = gr.Button("✨ Transformer", variant="primary", size="lg")
                    with gr.Column(scale=6):
                        compare = make_compare()
                        file_out = gr.File(label="Télécharger le résultat (PNG)", interactive=False)
                        info = gr.Markdown()
                state = gr.State(None)
                btn.click(studio_generate, [inp, style, size, intensity], [compare, file_out, state, info])
                intensity.change(studio_reblend, [state, intensity], [compare, file_out], show_progress="hidden")
                examples = example_photos()
                if examples:
                    gr.Examples(examples=examples, inputs=[inp], label="Photos d'exemple (jeu de test)")

            # ---------------- Webcam ----------------
            with gr.Tab("📷 Webcam live"):
                gr.Markdown("Autorise la caméra : le rendu se met à jour en direct (256 px).")
                with gr.Row():
                    with gr.Column():
                        cam = gr.Image(sources=["webcam"], type="pil", streaming=True, label="Caméra")
                        style_l = gr.Radio(labels, value=labels[0], label="Style")
                        inten_l = gr.Slider(0, 100, value=100, step=5, label="Intensité du style (%)")
                    live_out = gr.Image(label="Rendu en direct", type="pil", interactive=False)
                try:
                    cam.stream(live_fn, [cam, style_l, inten_l], live_out,
                               stream_every=0.2, time_limit=120, show_progress="hidden")
                except TypeError:
                    cam.stream(live_fn, [cam, style_l, inten_l], live_out)

            # ---------------- Video ----------------
            with gr.Tab("🎬 Vidéo"):
                gr.Markdown("Charge une courte vidéo : chaque image est transformée (le son n'est pas conservé).")
                with gr.Row():
                    with gr.Column():
                        vid_in = gr.Video(label="Vidéo")
                        style_v = gr.Radio(labels, value=labels[0], label="Style")
                        inten_v = gr.Slider(0, 100, value=100, step=5, label="Intensité du style (%)")
                        size_v = gr.Slider(256, 384, value=256, step=64, label="Résolution")
                        secs = gr.Slider(2, 15, value=6, step=1, label="Durée maximale traitée (s)")
                        vbtn = gr.Button("🎬 Transformer la vidéo", variant="primary", size="lg")
                    vid_out = gr.Video(label="Résultat")
                vbtn.click(process_video, [vid_in, style_v, size_v, inten_v, secs], vid_out)

            # ---------------- Tous les styles ----------------
            with gr.Tab("🖼️ Tous les styles"):
                inp2 = gr.Image(type="pil", label="Ta photo")
                size2 = gr.Slider(256, 512, value=256, step=64, label="Résolution")
                btn2 = gr.Button("Appliquer tous les styles", variant="primary")
                gallery = gr.Gallery(label="Résultats", columns=3, height="auto")
                btn2.click(stylize_all, [inp2, size2], gallery)

            # ---------------- Resultats ----------------
            with gr.Tab("📊 Résultats"):
                results = PROJECT_ROOT / "outputs" / "results"
                files = [results / "comparison.png"] + sorted(results.glob("progress_*.png"))
                files = [f for f in files if f.exists()]
                if files:
                    gr.Markdown("Grilles générées pendant le projet (`src.compare`).")
                    for f in files:
                        gr.Image(value=str(f), label=f.stem, interactive=False)
                else:
                    gr.Markdown("Aucune grille trouvée. Lance `python -m src.compare --num 4`.")

            # ---------------- Objectif ----------------
            with gr.Tab("🎯 Objectif & méthode"):
                gr.HTML(objective_html())

        gr.HTML(f"<div class='footer'>CycleGAN · PyTorch · inférence sur {DEVICE}</div>")
    return demo, launch_kwargs


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="auto", help="auto | cuda | cpu")
    parser.add_argument("--share", action="store_true")
    parser.add_argument("--port", type=int, default=None)
    args = parser.parse_args()

    styles = available_styles()
    if not styles:
        raise SystemExit("Aucun poids trouvé : lance d'abord un entraînement (checkpoints/<style>/G_B2A_latest.pth).")

    DEVICE = get_device(args.device)
    LABEL_TO_KEY = {STYLES[s]: s for s in styles}
    print(f"Styles disponibles : {', '.join(LABEL_TO_KEY)} | device : {DEVICE}")
    demo, launch_kwargs = build_demo()
    demo.launch(share=args.share, server_port=args.port, **launch_kwargs)
