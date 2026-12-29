"""Figures du balayage des sévérités (scénario kitti_meteo_severites) : une figure par effet météo.

    python scripts/figures_severites.py

Lit <sorties>/results/kitti_meteo_severites/tables/resultats.csv (produit par evaluate.py puis analyze.py) et écrit
dans .../figures/ :
    sev_brouillard.png, sev_pluie.png, sev_nuit.png       modèles affinés (phase A), source puis sévérités 1 à 5
    sev_robuste_<effet>.png                               idem avec les modèles « météo » (si entraînés)
    sev_courbes.png                                       mAP@50:95 en fonction de la sévérité, 3 effets
    severites.csv                                         tableau récapitulatif
"""
import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from dshift.paths import results_dir

SC = "kitti_meteo_severites"
RES = results_dir(SC)
FIG = RES / "figures"
FIG.mkdir(parents=True, exist_ok=True)
R = {(r["model"], r["domaine"]): r for r in csv.DictReader((RES / "tables" / "resultats.csv").open(encoding="utf-8"))}
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e4e3df"
CNN, TRF = "#2a78d6", "#eb6834"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.edgecolor": MUTED, "axes.labelcolor": INK,
                     "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.7, "axes.axisbelow": True,
                     "savefig.dpi": 200, "savefig.bbox": "tight", "legend.frameon": False, "axes.titlesize": 11,
                     "axes.titleweight": "bold", "axes.titlelocation": "left"})
EFFETS = [("brouillard", "Brouillard"), ("pluie", "Pluie"), ("nuit", "Nuit")]
ACCORD = {"brouillard": "Brouillard simulé", "pluie": "Pluie simulée", "nuit": "Nuit simulée"}
BASE = [("yolov8m__base", "YOLOv8-M affiné (CNN)", CNN, ""), ("rtdetr_l__base", "RT-DETR-L affiné (Transformer)", TRF, "")]
ROB = [("yolov8m__base", "YOLOv8-M affiné", CNN, ""), ("yolov8m__meteo", "YOLOv8-M + météo", CNN, "///"),
       ("rtdetr_l__base", "RT-DETR-L affiné", TRF, ""), ("rtdetr_l__meteo", "RT-DETR-L + météo", TRF, "///")]


def val(m, d):
    r = R.get((m, d))
    return float(r["mAP50_95"]) if r else None


def bars(key, label, models, name):
    doms = ["source"] + [f"{key}_s{k}" for k in range(1, 6)]
    labels = ["Source\n(temps clair)"] + [f"{label}\nsévérité {k}" for k in range(1, 6)]
    models = [m for m in models if val(m[0], "source") is not None]
    if not models:
        return
    fig, ax = plt.subplots(figsize=(10.5, 4.4))
    w = 0.8 / len(models)
    for i, (m, lab, col, hatch) in enumerate(models):
        xs = [x + (i - (len(models) - 1) / 2) * w for x in range(len(doms))]
        vs = [val(m, d) or 0 for d in doms]
        ax.bar(xs, vs, w * 0.95, color=col if not hatch else "white", edgecolor=col, hatch=hatch, linewidth=1.2, label=lab)
        for x, v in zip(xs, vs):
            ax.text(x, v + 0.01, f"{v:.2f}", ha="center", va="bottom", fontsize=8 if len(models) <= 2 else 6.5, color=INK)
    ax.set_xticks(range(len(doms)), labels)
    ax.set_ylabel("mAP@50:95")
    ax.set_ylim(0, 0.85)
    ax.set_title(f"{ACCORD[key]} : mAP@50:95 selon la sévérité (plus haut = meilleur)")
    ax.legend(loc="upper right", ncol=len(models), fontsize=9)
    ax.grid(axis="x", visible=False)
    fig.savefig(FIG / name, facecolor="white")
    plt.close(fig)
    print("figure", name)


rows = []
for key, label in EFFETS:
    bars(key, label, BASE, f"sev_{key}.png")
    if any(val(m, "source") is not None for m, *_ in ROB if m.endswith("meteo")):
        bars(key, label, ROB, f"sev_robuste_{key}.png")

fig, axes = plt.subplots(1, 3, figsize=(13, 3.8), sharey=True)
for ax, (key, label) in zip(axes, EFFETS):
    for m, lab, col, hatch in ROB:
        ys = [val(m, "source")] + [val(m, f"{key}_s{k}") for k in range(1, 6)]
        if ys[0] is None:
            continue
        ax.plot(range(6), ys, "--" if hatch else "-", marker="o", color=col, lw=2, ms=6, label=lab)
        for k, y in enumerate(ys):
            rows.append({"modele": m, "effet": label, "severite": k, "mAP50_95": y,
                         "degradation_%": round(100 * (ys[0] - y) / ys[0], 1) if ys[0] else ""})
    ax.set_xticks(range(6), ["source", "1", "2", "3", "4", "5"])
    ax.set_xlabel("sévérité")
    ax.set_title(label)
axes[0].set_ylabel("mAP@50:95")
axes[0].set_ylim(0, 0.8)
axes[-1].legend(fontsize=8.5, loc="lower left")
fig.savefig(FIG / "sev_courbes.png", facecolor="white")
plt.close(fig)
print("figure sev_courbes.png")
with (RES / "tables" / "severites.csv").open("w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=["modele", "effet", "severite", "mAP50_95", "degradation_%"])
    w.writeheader()
    w.writerows(rows)
print("écrit", RES / "tables" / "severites.csv")
