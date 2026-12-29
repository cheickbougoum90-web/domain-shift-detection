"""Qualité des conditions météo simulées (brouillard, pluie, nuit), pour les sévérités 1 à 5.

    python scripts/qualite_simulation.py --n 200
    python scripts/qualite_simulation.py --n 200 --reel nuit=D:/bdd/night pluie=D:/bdd/rainy brouillard=D:/bdd/foggy

Deux familles de mesures :

1. Fidélité à l'image d'origine (images appariées par construction : même scène, avec et sans perturbation)
   PSNR  (dB)  : 10·log10(255² / erreur quadratique moyenne). Plus il est bas, plus l'image est modifiée.
   SSIM  [0,1] : similarité de structure (luminance, contraste, structure locale ; fenêtre gaussienne 11 px,
                 σ = 1,5, sur l'image en niveaux de gris). 1 = identique.
   Ces mesures quantifient l'INTENSITÉ de la dégradation de chaque sévérité, à mettre en regard de la perte de mAP.

2. Ressemblance avec de vraies images de la même condition (option --reel, images non appariées)
   Comme il n'existe pas de vraie photo de nuit des scènes KITTI, on ne peut pas calculer de PSNR/SSIM
   « simulé contre réel ». On compare donc des statistiques d'image caractéristiques de chaque condition :
   luminance moyenne, contraste RMS, netteté (variance du laplacien), canal sombre (indicateur de brume), saturation.
   Pour chaque statistique, on calcule l'écart entre la moyenne des images simulées et celle des images réelles,
   en nombre d'écarts-types des images réelles (0 = identique en moyenne).

Sorties : <sorties>/qualite_simulation/qualite_fidelite.csv, qualite_realisme.csv, qualite_*.png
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

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from dshift.config import OUT, SEED, imread_rgb
from dshift.corruptions import corrupt
from dshift.datasets import kitti

EFFETS = [("brouillard", "Brouillard", "fog"), ("pluie", "Pluie", "rain"), ("nuit", "Nuit", "darkness")]


def psnr(a, b):
    mse = np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2)
    return 99.0 if mse == 0 else 10 * np.log10(255.0 ** 2 / mse)


def ssim(a, b):
    """SSIM de Wang et al. (2004) sur niveaux de gris, fenêtre gaussienne 11×11, σ = 1,5."""
    x = cv2.cvtColor(a, cv2.COLOR_RGB2GRAY).astype(np.float64)
    y = cv2.cvtColor(b, cv2.COLOR_RGB2GRAY).astype(np.float64)
    c1, c2 = (0.01 * 255) ** 2, (0.03 * 255) ** 2
    blur = lambda z: cv2.GaussianBlur(z, (11, 11), 1.5)
    mx, my = blur(x), blur(y)
    sxx, syy, sxy = blur(x * x) - mx ** 2, blur(y * y) - my ** 2, blur(x * y) - mx * my
    m = ((2 * mx * my + c1) * (2 * sxy + c2)) / ((mx ** 2 + my ** 2 + c1) * (sxx + syy + c2))
    return float(m.mean())


def stats(img):
    """Statistiques caractéristiques d'une condition (image RGB uint8)."""
    g = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY).astype(np.float64) / 255
    hsv = cv2.cvtColor(img, cv2.COLOR_RGB2HSV)
    dark = cv2.erode(img.min(axis=2), np.ones((15, 15), np.uint8)) / 255  # canal sombre (He et al., 2009)
    return {"luminance": g.mean(), "contraste_RMS": g.std(),
            "nettete": cv2.Laplacian((g * 255).astype(np.uint8), cv2.CV_64F).var(),
            "canal_sombre": dark.mean(), "saturation": hsv[..., 1].mean() / 255}


def load_real(folder: Path, n: int):
    files = sorted(p for p in folder.rglob("*") if p.suffix.lower() in (".jpg", ".jpeg", ".png"))
    random.Random(SEED).shuffle(files)
    return [cv2.resize(imread_rgb(p), (1242, 375), interpolation=cv2.INTER_AREA) for p in files[:n]]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n", type=int, default=200, help="nombre d'images de test KITTI utilisées")
    ap.add_argument("--reel", nargs="*", default=[], help="effet=dossier d'images réelles (brouillard, pluie, nuit)")
    a = ap.parse_args()
    out = OUT / "qualite_simulation"
    out.mkdir(parents=True, exist_ok=True)

    samples = kitti("val", 1000)[: a.n]  # mêmes images que le test (graine 0), les n premières
    clean = [imread_rgb(s["path"]) for s in samples]
    rows, sim_stats = [], {}
    for key, lab, op in EFFETS:
        for sev in range(1, 6):
            p, q, st = [], [], []
            for s, img in zip(samples, clean):
                pert = corrupt(img, op, sev, seed=s["id"])  # exactement les images du test
                p.append(psnr(img, pert))
                q.append(ssim(img, pert))
                st.append(stats(pert))
            sim_stats[(key, sev)] = st
            rows.append({"effet": lab, "severite": sev, "PSNR_dB": round(float(np.mean(p)), 2),
                         "PSNR_ecart_type": round(float(np.std(p)), 2), "SSIM": round(float(np.mean(q)), 4),
                         "SSIM_ecart_type": round(float(np.std(q)), 4)})
            print(f"{lab:10s} sévérité {sev} : PSNR {np.mean(p):5.2f} dB   SSIM {np.mean(q):.3f}", flush=True)
    with (out / "qualite_fidelite.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    # figure : PSNR et SSIM selon la sévérité
    colors = {"Brouillard": "#7a7975", "Pluie": "#2a78d6", "Nuit": "#0f3f80"}
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
    for metric, ax, ylab in [("PSNR_dB", axes[0], "PSNR (dB) — plus bas = image plus modifiée"),
                             ("SSIM", axes[1], "SSIM — plus bas = structure plus altérée")]:
        for _, lab, _ in EFFETS:
            ys = [r[metric] for r in rows if r["effet"] == lab]
            ax.plot(range(1, 6), ys, marker="o", lw=2, color=colors[lab], label=lab,
                    ls={"Brouillard": "-", "Pluie": "--", "Nuit": ":"}[lab])
        ax.set_xticks(range(1, 6))
        ax.set_xlabel("sévérité")
        ax.set_ylabel(ylab)
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(alpha=0.3)
    axes[1].legend(frameon=False)
    axes[0].set_title("Intensité de la dégradation par rapport à l'image d'origine", loc="left", fontweight="bold")
    fig.savefig(out / "qualite_fidelite.png", dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)

    # ressemblance avec de vraies images (facultatif)
    real = dict(x.split("=", 1) for x in a.reel)
    if real:
        ref_clean = [stats(img) for img in clean]
        rrows = []
        for key, lab, _ in EFFETS:
            if key not in real:
                continue
            imgs = load_real(Path(real[key]), a.n)
            if not imgs:
                print("aucune image dans", real[key])
                continue
            rs = [stats(img) for img in imgs]
            for name in rs[0]:
                mu, sd = np.mean([r[name] for r in rs]), np.std([r[name] for r in rs]) + 1e-9
                row = {"effet": lab, "statistique": name, "reel_moyenne": round(mu, 4),
                       "kitti_clair_ecart": round((np.mean([r[name] for r in ref_clean]) - mu) / sd, 2)}
                for sev in range(1, 6):
                    row[f"sev{sev}_ecart"] = round((np.mean([r[name] for r in sim_stats[(key, sev)]]) - mu) / sd, 2)
                rrows.append(row)
            print(f"{lab} : {len(imgs)} images réelles comparées")
        if rrows:
            with (out / "qualite_realisme.csv").open("w", newline="", encoding="utf-8") as f:
                w = csv.DictWriter(f, fieldnames=list(rrows[0]))
                w.writeheader()
                w.writerows(rrows)
    print("Résultats dans", out)


if __name__ == "__main__":
    main()
