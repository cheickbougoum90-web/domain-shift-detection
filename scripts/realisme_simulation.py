"""Réalisme des conditions simulées, mesuré sans images appariées : KID et reconnaissance par CLIP.

    python scripts/realisme_simulation.py --n 300 --reel clair=<dossier> nuit=<dossier> pluie=<dossier> brouillard=<dossier>
    python scripts/realisme_simulation.py --n 300 --reel ... --clip        # ajoute la reconnaissance par CLIP

Les images réelles (par exemple BDD100K, rangées par condition) ne montrent pas les mêmes scènes que KITTI : on
compare donc des ENSEMBLES d'images, et TOUTES les sévérités (1 à 5) de chaque effet, sans en choisir une à l'avance.

KID (Kernel Inception Distance, Bińkowski et al., 2018) : distance entre la distribution des caractéristiques
Inception-v3 (2 048 valeurs par image) de deux ensembles ; estimateur sans biais, fiable avec quelques centaines
d'images ; noyau polynomial de degré 3 ; moyenne sur 50 sous-ensembles de 100 images ; valeurs ×1000. 0 = identiques.

Pour séparer l'effet de la météo de celui de la caméra et des villes (KITTI ≠ BDD100K), trois repères par effet :
    plancher : KID(KITTI clair, réel clair)       écart dû à la seule différence de jeu de données
    départ   : KID(KITTI clair, réel <effet>)      écart avant simulation
    simulé   : KID(KITTI <effet> sév. k, réel <effet>)
    rapprochement (%) = 100 × (départ − simulé) / (départ − plancher)
      100 % : la simulation comble tout l'écart dû à la météo ; 0 % : aucun effet ; < 0 : elle éloigne.
      Non calculé (vide) quand l'écart dû à la météo est trop faible devant le plancher pour conclure.
La sévérité la plus réaliste est celle dont la KID est la plus basse (elle n'est pas fixée à l'avance).

CLIP (Radford et al., 2021), zéro-coup : probabilité que l'image soit reconnue comme « route la nuit », « sous la
pluie », « dans le brouillard » ou « par temps clair ». Mesurée aussi sur les vraies images, comme référence.

Cadrage commun : chaque image est ramenée au format de KITTI (largeur 1 242 px, bande centrale de 375 px de haut),
pour que la forme des images ne biaise pas la comparaison. Sorties : <sorties>/qualite_simulation/realisme_*.
"""
from __future__ import annotations

import argparse
import csv
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import cv2
import matplotlib
import numpy as np
import torch

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from dshift.config import OUT, SEED, get_device, imread_rgb
from dshift.corruptions import corrupt
from dshift.datasets import kitti

EFFETS = [("brouillard", "Brouillard", "fog"), ("pluie", "Pluie", "rain"), ("nuit", "Nuit", "darkness")]
REEL = {"Brouillard": "Brouillard réel", "Pluie": "Pluie réelle", "Nuit": "Nuit réelle"}
PROMPTS = {"clair": "a photo of a road in clear weather during the day", "nuit": "a photo of a road at night",
           "pluie": "a photo of a road in the rain", "brouillard": "a photo of a road in thick fog"}


def kitti_frame(img):
    """Ramène une image au cadrage KITTI : largeur 1 242, bande centrale de 375 px."""
    h, w = img.shape[:2]
    nh = round(h * 1242 / w)
    img = cv2.resize(img, (1242, nh), interpolation=cv2.INTER_AREA)
    if nh >= 375:
        y = (nh - 375) // 2
        return img[y:y + 375]
    return cv2.copyMakeBorder(img, 0, 375 - nh, 0, 0, cv2.BORDER_REFLECT)


def load_real(folder, n):
    files = sorted(p for p in Path(folder).rglob("*") if p.suffix.lower() in (".jpg", ".jpeg", ".png"))
    random.Random(SEED).shuffle(files)
    return [kitti_frame(imread_rgb(p)) for p in files[:n]]


class Inception:
    def __init__(self, device):
        import torchvision

        self.net = torchvision.models.inception_v3(weights="IMAGENET1K_V1").eval().to(device)
        self.net.fc = torch.nn.Identity()
        self.device = device
        self.mean = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
        self.std = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)

    @torch.no_grad()
    def __call__(self, imgs, bs=32):
        out = []
        for i in range(0, len(imgs), bs):
            x = torch.from_numpy(np.stack([cv2.resize(im, (299, 299), interpolation=cv2.INTER_AREA) for im in imgs[i:i + bs]]))
            x = x.to(self.device).permute(0, 3, 1, 2).float().div(255)
            out.append(self.net((x - self.mean) / self.std).cpu().numpy())
        return np.concatenate(out).astype(np.float64)


def kid(f1, f2, n_sub=50, m=100, seed=SEED):
    """KID sans biais (MMD² à noyau polynomial (x·y/d + 1)³), moyenne et écart-type sur des sous-ensembles."""
    rng = np.random.default_rng(seed)
    d, m = f1.shape[1], min(m, int(0.8 * len(f1)), int(0.8 * len(f2)))
    vals = []
    for _ in range(n_sub):
        x, y = f1[rng.choice(len(f1), m, replace=False)], f2[rng.choice(len(f2), m, replace=False)]
        kxx, kyy, kxy = (x @ x.T / d + 1) ** 3, (y @ y.T / d + 1) ** 3, (x @ y.T / d + 1) ** 3
        vals.append((kxx.sum() - np.trace(kxx)) / (m * (m - 1)) + (kyy.sum() - np.trace(kyy)) / (m * (m - 1))
                    - 2 * kxy.mean())
    return 1000 * float(np.mean(vals)), 1000 * float(np.std(vals))


class Clip:
    def __init__(self, device):
        import os

        # chargement des poids sur un seul fil : le chargement parallèle de transformers plante sous Windows
        # avec Python 3.15 (access violation dans core_model_loading)
        os.environ.setdefault("HF_DEACTIVATE_ASYNC_LOAD", "1")
        from transformers import CLIPModel, CLIPProcessor

        name = "openai/clip-vit-base-patch32"
        self.model, self.proc, self.device = CLIPModel.from_pretrained(name).eval().to(device), CLIPProcessor.from_pretrained(name), device
        self.keys = list(PROMPTS)

    @torch.no_grad()
    def __call__(self, imgs, bs=32):
        probs = []
        for i in range(0, len(imgs), bs):
            inp = self.proc(text=[PROMPTS[k] for k in self.keys], images=list(imgs[i:i + bs]), return_tensors="pt", padding=True)
            inp = {k: v.to(self.device) for k, v in inp.items()}
            probs.append(self.model(**inp).logits_per_image.softmax(-1).cpu().numpy())
        return dict(zip(self.keys, np.concatenate(probs).mean(0)))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n", type=int, default=300, help="images par ensemble")
    ap.add_argument("--reel", nargs="+", required=True, help="condition=dossier ; conditions : clair, nuit, pluie, brouillard")
    ap.add_argument("--clip", action="store_true")
    a = ap.parse_args()
    real_dirs = dict(x.split("=", 1) for x in a.reel)
    out = OUT / "qualite_simulation"
    out.mkdir(parents=True, exist_ok=True)
    dev = get_device()

    samples = kitti("val", 1000)[: a.n]  # images du test (mêmes perturbations que l'évaluation)
    clean = [imread_rgb(s["path"]) for s in samples]
    sets = {("kitti", "clair", 0): clean}
    for key, _, op in EFFETS:
        for sev in range(1, 6):
            sets[("kitti", key, sev)] = [corrupt(im, op, sev, seed=s["id"]) for s, im in zip(samples, clean)]
    for cond, folder in real_dirs.items():
        imgs = load_real(folder, a.n)
        print(f"réel « {cond} » : {len(imgs)} images ({folder})", flush=True)
        if imgs:
            sets[("reel", cond, 0)] = imgs

    inc = Inception(dev)
    feats = {k: inc(v) for k, v in sets.items()}
    print("caractéristiques Inception calculées", flush=True)

    rows = []
    floor = kid(feats[("kitti", "clair", 0)], feats[("reel", "clair", 0)])[0] if ("reel", "clair", 0) in feats else None
    if floor is not None:
        print(f"plancher KID(KITTI clair, réel clair) = {floor:.1f}")
    for key, lab, _ in EFFETS:
        if ("reel", key, 0) not in feats:
            continue
        ref = feats[("reel", key, 0)]
        start = kid(feats[("kitti", "clair", 0)], ref)[0]
        base = floor if floor is not None else 0.0
        for sev in range(0, 6):
            f = feats[("kitti", "clair", 0)] if sev == 0 else feats[("kitti", key, sev)]
            mu, sd = kid(f, ref)
            # rapprochement interprétable seulement si la météo creuse un écart net par rapport au plancher
            rapp = 100 * (start - mu) / (start - base) if start - base > 0.5 * max(base, 1.0) else float("nan")
            rows.append({"effet": lab, "severite": sev, "KID_x1000": round(mu, 2), "KID_ecart_type": round(sd, 2),
                         "KID_depart": round(start, 2), "KID_plancher": round(floor, 2) if floor is not None else "",
                         "rapprochement_%": round(rapp, 1)})
            print(f"{lab:10s} sév. {sev} : KID {mu:6.1f} ± {sd:4.1f}   rapprochement {rapp:6.1f} %", flush=True)
    if rows:
        with (out / "realisme_kid.csv").open("w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
        effs = [lab for _, lab, _ in EFFETS if any(r["effet"] == lab for r in rows)]
        fig, axes = plt.subplots(1, len(effs), figsize=(4.3 * len(effs), 3.6), squeeze=False)
        for ax, lab in zip(axes[0], effs):
            rr = [r for r in rows if r["effet"] == lab]
            ax.errorbar([r["severite"] for r in rr], [r["KID_x1000"] for r in rr], yerr=[r["KID_ecart_type"] for r in rr],
                        marker="o", lw=2, color="#2a78d6", capsize=3, label="KITTI simulé vs réel")
            if floor is not None:
                ax.axhline(floor, ls="--", color="#7a7975", lw=1.2, label="plancher (caméra, villes)")
            best = min(rr[1:], key=lambda r: r["KID_x1000"])
            ax.scatter([best["severite"]], [best["KID_x1000"]], s=140, facecolors="none", edgecolors="#eb6834", lw=2,
                       zorder=4, label="sévérité la plus réaliste")
            ax.set_xticks(range(6), ["clair", "1", "2", "3", "4", "5"])
            ax.set_xlabel("sévérité simulée")
            ax.set_title(f"Comparé à : {REEL[lab].lower()}", loc="left", fontweight="bold")
            ax.spines[["top", "right"]].set_visible(False)
            ax.grid(alpha=0.3)
        axes[0][0].set_ylabel("KID ×1000 (plus bas = plus réaliste)")
        axes[0][0].legend(fontsize=8, frameon=False)
        fig.savefig(out / "realisme_kid.png", dpi=200, bbox_inches="tight", facecolor="white")
        plt.close(fig)

    if a.clip:
        clip = Clip(dev)
        crow = []
        for (src, cond, sev), imgs in sets.items():
            p = clip(imgs)
            crow.append({"ensemble": f"{src} {cond}" + (f" sév. {sev}" if sev else ""), "source": src, "condition": cond,
                         "severite": sev, **{f"P({k})": round(float(v), 3) for k, v in p.items()}})
            print(crow[-1], flush=True)
        with (out / "realisme_clip.csv").open("w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=list(crow[0]))
            w.writeheader()
            w.writerows(crow)
        fig, axes = plt.subplots(1, 3, figsize=(12.5, 3.6), sharey=True)
        for ax, (key, lab, _) in zip(axes, EFFETS):
            ys = [next(r[f"P({key})"] for r in crow if r["source"] == "kitti" and r["condition"] == ("clair" if s == 0 else key)
                       and r["severite"] == s) for s in range(6)]
            ax.plot(range(6), ys, marker="o", lw=2, color="#2a78d6", label="KITTI simulé")
            real = [r[f"P({key})"] for r in crow if r["source"] == "reel" and r["condition"] == key]
            if real:
                ax.axhline(real[0], ls="--", color="#eb6834", lw=1.5, label="vraies images")
            ax.set_xticks(range(6), ["clair", "1", "2", "3", "4", "5"])
            ax.set_xlabel("sévérité simulée")
            ax.set_title(f"P(« {lab.lower()} ») selon CLIP", loc="left", fontweight="bold")
            ax.spines[["top", "right"]].set_visible(False)
            ax.grid(alpha=0.3)
        axes[0].set_ylabel("probabilité moyenne")
        axes[0].set_ylim(0, 1)
        axes[0].legend(fontsize=8, frameon=False)
        fig.savefig(out / "realisme_clip.png", dpi=200, bbox_inches="tight", facecolor="white")
        plt.close(fig)
    print("Résultats dans", out)


if __name__ == "__main__":
    main()
