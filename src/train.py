"""
src/train.py
------------
Boucle d'entrainement CycleGAN.

Lancer (depuis la racine du projet) :
    python -m src.train --config configs/monet.yaml

Test rapide (quelques minutes, pour verifier que tout tourne) :
    python -m src.train --config configs/monet.yaml --epoch_size 100 --n_epochs 1 --n_epochs_decay 1

Reprendre un entrainement interrompu :
    python -m src.train --config configs/monet.yaml --resume

Notation : A = peintures, B = photos
    G_A2B : peinture -> photo        D_A : juge les peintures
    G_B2A : photo -> peinture (final) D_B : juge les photos
"""

import argparse
import time
from itertools import chain
from pathlib import Path

import torch
import yaml
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm

from src.dataset import create_dataloader
from src.losses import GANLoss, cycle_loss, identity_loss
from src.models.discriminator import PatchDiscriminator
from src.models.generator import ResnetGenerator
from src.utils import (
    ImagePool,
    get_scheduler,
    load_checkpoint,
    save_checkpoint,
    save_generator,
    save_samples,
    set_seed,
)


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--config", required=True)
    p.add_argument("--resume", action="store_true", help="reprendre depuis latest.pth")
    # Overrides pratiques pour les tests rapides
    p.add_argument("--epoch_size", type=int, default=None)
    p.add_argument("--n_epochs", type=int, default=None)
    p.add_argument("--n_epochs_decay", type=int, default=None)
    return p.parse_args()


def set_requires_grad(nets, flag):
    for net in nets:
        for p in net.parameters():
            p.requires_grad = flag


def main():
    args = parse_args()
    with open(args.config, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    for key in ("epoch_size", "n_epochs", "n_epochs_decay"):
        if getattr(args, key) is not None:
            cfg[key] = getattr(args, key)

    set_seed(cfg.get("seed", 42))
    device = torch.device(cfg.get("device", "cuda") if torch.cuda.is_available() else "cpu")
    use_amp = bool(cfg.get("use_amp", True)) and device.type == "cuda"
    torch.backends.cudnn.benchmark = True
    print(f"Device : {device} | AMP : {use_amp} | style : {cfg['style']}")

    # ---------------- Donnees ----------------
    loader = create_dataloader(cfg, "train")
    print(f"Iterations par epoch : {len(loader)}")

    # ---------------- Modeles ----------------
    ngf, ndf, nb = cfg.get("ngf", 64), cfg.get("ndf", 64), cfg.get("n_res_blocks", 9)
    G_A2B = ResnetGenerator(ngf=ngf, n_blocks=nb).to(device)
    G_B2A = ResnetGenerator(ngf=ngf, n_blocks=nb).to(device)
    D_A = PatchDiscriminator(ndf=ndf).to(device)
    D_B = PatchDiscriminator(ndf=ndf).to(device)

    # ---------------- Losses, optimiseurs, schedulers ----------------
    gan = GANLoss().to(device)
    lam_cyc = cfg.get("lambda_cycle", 10.0)
    lam_idt = cfg.get("lambda_identity", 5.0)

    betas = (cfg.get("beta1", 0.5), 0.999)
    lr = cfg.get("lr", 2e-4)
    opt_G = torch.optim.Adam(chain(G_A2B.parameters(), G_B2A.parameters()), lr=lr, betas=betas)
    opt_D = torch.optim.Adam(chain(D_A.parameters(), D_B.parameters()), lr=lr, betas=betas)
    n_epochs, n_decay = cfg.get("n_epochs", 100), cfg.get("n_epochs_decay", 100)
    sched_G = get_scheduler(opt_G, n_epochs, n_decay)
    sched_D = get_scheduler(opt_D, n_epochs, n_decay)
    total_epochs = n_epochs + n_decay

    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    pool_A = ImagePool(cfg.get("pool_size", 50))  # fausses peintures
    pool_B = ImagePool(cfg.get("pool_size", 50))  # fausses photos

    models = {"G_A2B": G_A2B, "G_B2A": G_B2A, "D_A": D_A, "D_B": D_B}
    optimizers = {"G": opt_G, "D": opt_D}
    schedulers = {"G": sched_G, "D": sched_D}

    # ---------------- Dossiers & reprise ----------------
    ckpt_dir = Path(cfg["checkpoint_dir"])
    sample_dir = Path(cfg["sample_dir"])
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    sample_dir.mkdir(parents=True, exist_ok=True)
    writer = SummaryWriter(cfg["log_dir"])

    start_epoch = 0
    latest = ckpt_dir / "latest.pth"
    if args.resume:
        if latest.exists():
            start_epoch = load_checkpoint(latest, models, optimizers, schedulers, scaler, device)
            print(f"Reprise apres l'epoch {start_epoch}")
        else:
            print("Aucun checkpoint trouve, on demarre de zero.")

    save_every = cfg.get("save_every", 5)
    sample_every = cfg.get("sample_every", 200)
    log_every = 50
    global_step = start_epoch * len(loader)

    # ---------------- Boucle ----------------
    for epoch in range(start_epoch + 1, total_epochs + 1):
        t0 = time.time()
        pbar = tqdm(loader, desc=f"Epoch {epoch}/{total_epochs}", leave=False)

        for i, batch in enumerate(pbar):
            real_A = batch["A"].to(device, non_blocking=True)
            real_B = batch["B"].to(device, non_blocking=True)

            # ===== 1) Generateurs =====
            set_requires_grad([D_A, D_B], False)
            opt_G.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, enabled=use_amp):
                fake_B = G_A2B(real_A)   # peinture -> photo
                rec_A = G_B2A(fake_B)    # ... -> peinture (cycle)
                fake_A = G_B2A(real_B)   # photo -> peinture
                rec_B = G_A2B(fake_A)    # ... -> photo (cycle)

                idt_A = G_B2A(real_A)    # identity : une peinture reste une peinture
                idt_B = G_A2B(real_B)    # identity : une photo reste une photo

                loss_gan_A2B = gan(D_B(fake_B), True)
                loss_gan_B2A = gan(D_A(fake_A), True)
                loss_cyc = cycle_loss(rec_A, real_A, lam_cyc) + cycle_loss(rec_B, real_B, lam_cyc)
                loss_idt = identity_loss(idt_A, real_A, lam_idt) + identity_loss(idt_B, real_B, lam_idt)
                loss_G = loss_gan_A2B + loss_gan_B2A + loss_cyc + loss_idt
            scaler.scale(loss_G).backward()
            scaler.step(opt_G)

            # ===== 2) Discriminateurs =====
            set_requires_grad([D_A, D_B], True)
            opt_D.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, enabled=use_amp):
                fake_B_p = pool_B.query(fake_B)
                fake_A_p = pool_A.query(fake_A)
                loss_D_B = 0.5 * (gan(D_B(real_B), True) + gan(D_B(fake_B_p), False))
                loss_D_A = 0.5 * (gan(D_A(real_A), True) + gan(D_A(fake_A_p), False))
                loss_D = loss_D_A + loss_D_B
            scaler.scale(loss_D).backward()
            scaler.step(opt_D)
            scaler.update()

            global_step += 1

            # ----- Logs -----
            if i % log_every == 0:
                vals = {
                    "G_total": loss_G.item(),
                    "G_gan_A2B": loss_gan_A2B.item(),
                    "G_gan_B2A": loss_gan_B2A.item(),
                    "G_cycle": loss_cyc.item(),
                    "G_identity": loss_idt.item(),
                    "D_A": loss_D_A.item(),
                    "D_B": loss_D_B.item(),
                }
                for k, v in vals.items():
                    writer.add_scalar(f"loss/{k}", v, global_step)
                pbar.set_postfix(G=f"{vals['G_total']:.2f}", D=f"{vals['D_A'] + vals['D_B']:.2f}")

            if i % sample_every == 0:
                save_samples(
                    sample_dir / f"epoch{epoch:03d}_iter{i:05d}.png",
                    *(t.detach().float() for t in (real_A, fake_B, rec_A, real_B, fake_A, rec_B)),
                )

        # ----- Fin d'epoch -----
        sched_G.step()
        sched_D.step()
        writer.add_scalar("lr", opt_G.param_groups[0]["lr"], epoch)

        save_checkpoint(latest, epoch, models, optimizers, schedulers, scaler)
        save_generator(ckpt_dir / "G_B2A_latest.pth", G_B2A)
        if epoch % save_every == 0 or epoch == total_epochs:
            save_checkpoint(ckpt_dir / f"epoch_{epoch}.pth", epoch, models, optimizers, schedulers, scaler)
            save_generator(ckpt_dir / f"G_B2A_epoch_{epoch}.pth", G_B2A)

        print(f"Epoch {epoch}/{total_epochs} terminee en {(time.time() - t0) / 60:.1f} min "
              f"| lr = {opt_G.param_groups[0]['lr']:.6f}")

    writer.close()
    print("Entrainement termine.")


if __name__ == "__main__":
    main()
