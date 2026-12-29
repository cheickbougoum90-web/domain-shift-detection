"""Tables et figures d'un scénario, à partir des prédictions en cache.

Sorties dans <outputs>/results/<scénario>/ :
    tables/resultats.csv        une ligne par (modèle, domaine) : mAP@50, mAP@50:95, précision, rappel, AP par taille
    tables/ecart_domaine.csv    écart source − cible et dégradation relative (%) pour chaque cible
    tables/ap_par_classe.csv    AP de chaque classe, sur la source et sur chaque cible
    tables/amelioration.csv     effet de l'augmentation (modèle « aug » comparé à son témoin « base »)
    figures/*.png, RESULTATS.md (synthèse lisible, à joindre au rapport)
"""
import argparse
import csv
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from dshift.config import CLASS_FR, GROUP, GROUP_COLOR, GROUP_ORDER, MODEL_LABEL, MODELS, VARIANT_LABEL, label
from dshift.datasets import read_image
from dshift.evaluation import best_f1_threshold, coco_metrics, load_preds, make_coco, match_stats
from dshift.paths import results_dir
from dshift.scenarios import SCENARIOS, load_split

ap = argparse.ArgumentParser()
ap.add_argument("--scenario", required=True, choices=list(SCENARIOS))
args = ap.parse_args()
sc = SCENARIOS[args.scenario]
res = results_dir(args.scenario)
TAB, FIG = res / "tables", res / "figures"
TAB.mkdir(parents=True, exist_ok=True)
FIG.mkdir(parents=True, exist_ok=True)
INK, MUTED, GRID, SURFACE = "#0b0b0b", "#52514e", "#e4e3df", "#ffffff"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.edgecolor": MUTED, "axes.labelcolor": INK,
                     "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.7, "axes.axisbelow": True,
                     "savefig.dpi": 200, "savefig.bbox": "tight", "legend.frameon": False, "axes.titlesize": 10,
                     "axes.titleweight": "bold", "axes.titlelocation": "left"})
VAR_COLOR = {"": "#c3c2b7", "base": "#2a78d6", "aug": "#eb6834", "meteo": "#1baf7a"}

splits = ["source"] + list(sc["targets"])
SPLIT_LABEL = {"source": "Source"} | {k: v[0] for k, v in sc["targets"].items()}
GT = {s: json.loads((res / "gt" / f"{s}.json").read_text(encoding="utf-8")) for s in splits if (res / "gt" / f"{s}.json").exists()}
cats = [c["id"] for c in next(iter(GT.values()))["categories"]]
COCO = {s: make_coco(g) for s, g in GT.items()}
timing = json.loads((res / "timing.json").read_text(encoding="utf-8")) if (res / "timing.json").exists() else {}
pred_root = res / "predictions"
found = sorted(p.name for p in pred_root.iterdir() if (p / "source.json").exists()) if pred_root.exists() else []
if not found:
    sys.exit("Aucune prédiction : lancer d'abord scripts/evaluate.py")


def order_key(m):
    arch, _, var = m.partition("__")
    return (GROUP_ORDER.index(GROUP.get(arch, "Transformer")), (MODELS + ["rtdetr_l"]).index(arch) if arch in MODELS + ["rtdetr_l"] else 99,
            ["", "base", "aug", "meteo"].index(var) if var in ("", "base", "aug", "meteo") else 9)


models = sorted(found, key=order_key)


def write(name, rows):
    if not rows:
        return
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with (TAB / name).open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    print("écrit", name, len(rows))


# ---------------------------------------------------------------- métriques
R, PC = {}, []
for m in models:
    arch, _, var = m.partition("__")
    src = load_preds(pred_root / m / "source.json")
    thr = best_f1_threshold(GT["source"], src, cats)  # seuil fixé sur la source, gelé sur les cibles
    for s in splits:
        p = pred_root / m / f"{s}.json"
        if not p.exists() or s not in GT:
            continue
        rows = load_preds(p)
        cm = coco_metrics(COCO[s], rows, cats)
        ms = match_stats(GT[s], rows, cats, thr)
        R[(m, s)] = {"model": m, "architecture": MODEL_LABEL.get(arch, arch), "variante": VARIANT_LABEL.get(var or "coco"),
                     "groupe": GROUP.get(arch, ""), "domaine": s, "domaine_label": SPLIT_LABEL[s], "n_images": len(GT[s]["images"]),
                     "mAP50": round(cm["AP50"], 4), "mAP50_95": round(cm["mAP"], 4), "precision": round(ms["precision"], 4),
                     "rappel": round(ms["recall"], 4), "F1": round(ms["f1"], 4), "seuil_confiance": thr,
                     "AP_petits": round(cm["APs"], 4), "AP_moyens": round(cm["APm"], 4), "AP_grands": round(cm["APl"], 4),
                     "latence_ms": timing.get(m, {}).get("latency_ms", ""), "FPS": timing.get(m, {}).get("fps", ""),
                     "params_M": timing.get(m, {}).get("params_M", "")}
        for c in sc["classes"]:
            PC.append({"model": m, "domaine": s, "classe": CLASS_FR.get(c, str(c)),
                       "AP50_95": round(cm["per_class"].get(c, float("nan")), 4), "AP50": round(cm["per_class50"].get(c, float("nan")), 4),
                       "n_objets": sum(1 for a in GT[s]["annotations"] if a["category_id"] == cats[sc["classes"].index(c)] and not a["iscrowd"])})
write("resultats.csv", list(R.values()))
write("ap_par_classe.csv", PC)

gap = []
for m in models:
    for t in sc["targets"]:
        if (m, "source") in R and (m, t) in R:
            a, b = R[(m, "source")], R[(m, t)]
            gap.append({"model": m, "cible": t, "cible_label": SPLIT_LABEL[t],
                        "mAP50_95_source": a["mAP50_95"], "mAP50_95_cible": b["mAP50_95"],
                        "ecart_mAP50_95": round(a["mAP50_95"] - b["mAP50_95"], 4),
                        "degradation_%_mAP50_95": round(100 * (a["mAP50_95"] - b["mAP50_95"]) / max(a["mAP50_95"], 1e-9), 1),
                        "mAP50_source": a["mAP50"], "mAP50_cible": b["mAP50"], "ecart_mAP50": round(a["mAP50"] - b["mAP50"], 4),
                        "degradation_%_mAP50": round(100 * (a["mAP50"] - b["mAP50"]) / max(a["mAP50"], 1e-9), 1),
                        "rappel_source": a["rappel"], "rappel_cible": b["rappel"]})
write("ecart_domaine.csv", gap)
G = {(g["model"], g["cible"]): g for g in gap}

imp = []
for m in models:
    arch, _, var = m.partition("__")
    if var in ("aug", "meteo") and f"{arch}__base" in models:
        for s in splits:
            if (m, s) in R and (f"{arch}__base", s) in R:
                b, a = R[(f"{arch}__base", s)], R[(m, s)]
                row = {"architecture": MODEL_LABEL.get(arch, arch), "variante": VARIANT_LABEL.get(var, var), "domaine": s, "domaine_label": SPLIT_LABEL[s],
                       "mAP50_95_temoin": b["mAP50_95"], "mAP50_95_augmentation": a["mAP50_95"],
                       "gain_mAP50_95": round(a["mAP50_95"] - b["mAP50_95"], 4), "mAP50_temoin": b["mAP50"],
                       "mAP50_augmentation": a["mAP50"], "gain_mAP50": round(a["mAP50"] - b["mAP50"], 4)}
                if s != "source":
                    row["degradation_%_temoin"] = G[(f"{arch}__base", s)]["degradation_%_mAP50_95"]
                    row["degradation_%_augmentation"] = G[(m, s)]["degradation_%_mAP50_95"]
                imp.append(row)
write("amelioration.csv", imp)

# ---------------------------------------------------------------- figures
main = sc["main_target"]
short = {m: MODEL_LABEL.get(m.split("__")[0], m).replace("Faster R-CNN", "FRCNN") + {"": "", "base": "\naffiné", "aug": "\naffiné+aug", "meteo": "\naffiné+météo"}.get(m.partition("__")[2], "") for m in models}


def color(m):
    return VAR_COLOR.get(m.partition("__")[2], MUTED)


def save(fig, name):
    fig.savefig(FIG / name)
    plt.close(fig)
    print("figure", name)


# 1. exemples d'images source / cibles
try:
    ex = {s: load_split(args.scenario, s, len(GT[s]["images"])) for s in splits}
    fig, axes = plt.subplots(1, len(splits), figsize=(3.6 * len(splits), 2.4), squeeze=False)
    for ax, s in zip(axes[0], splits):
        ax.imshow(read_image(ex[s][0]))
        ax.set_title(SPLIT_LABEL[s], fontsize=8.5, loc="center", fontweight="normal")
        ax.axis("off")
    fig.tight_layout()
    save(fig, "fig1_domaines.png")
except Exception as e:  # noqa: BLE001
    ex = None
    print("fig1 non produite :", e)

# 2. source contre cible principale
fig, ax = plt.subplots(figsize=(max(6.5, 1.15 * len(models)), 3.6))
x = np.arange(len(models))
src = [R[(m, "source")]["mAP50_95"] for m in models]
tgt = [R.get((m, main), {}).get("mAP50_95", np.nan) for m in models]
ax.bar(x - 0.2, src, 0.38, color=[color(m) for m in models], alpha=0.4)
ax.bar(x + 0.2, tgt, 0.38, color=[color(m) for m in models])
for xi, (a, b) in enumerate(zip(src, tgt)):
    ax.text(xi - 0.2, a + 0.006, f"{a:.2f}", ha="center", fontsize=7, color=MUTED)
    if np.isfinite(b):
        ax.text(xi + 0.2, b + 0.006, f"{b:.2f}", ha="center", fontsize=7)
ax.set_xticks(x, [short[m] for m in models], fontsize=7.5)
ax.set_ylabel("mAP@50:95")
ax.set_title(f"Source (barres claires) contre cible « {SPLIT_LABEL[main]} » (barres pleines)")
ax.grid(axis="x", visible=False)
present = [k for k in ("", "base", "aug", "meteo") if any(m.partition("__")[2] == k for m in models)]  # variantes présentes seulement
handles = [plt.Rectangle((0, 0), 1, 1, color=VAR_COLOR[k]) for k in present]
names = {"": "poids COCO", "base": "affiné sur la source", "aug": "affiné + augmentation", "meteo": "affiné + météo simulée"}
ax.legend(handles, [names[k] for k in present], fontsize=7.5, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.2))
save(fig, "fig2_source_vs_cible.png")

# 3. dégradation relative par cible
targets = list(sc["targets"])
fig, ax = plt.subplots(figsize=(max(6.5, 1.15 * len(models)), 3.6))
w = 0.8 / len(targets)
shade = ["#b9d3f2", "#6fa5e6", "#2a78d6", "#0f3f80"]
for k, t in enumerate(targets):
    v = [G.get((m, t), {}).get("degradation_%_mAP50_95", np.nan) for m in models]
    xs = x + (k - (len(targets) - 1) / 2) * w
    col = shade[min(k + (4 - len(targets)), 3)] if len(targets) <= 4 else plt.cm.Blues(0.3 + 0.65 * k / (len(targets) - 1))
    ax.bar(xs, v, w * 0.92, color=col, label=SPLIT_LABEL[t])
    for xi, vi in zip(xs, v):
        if np.isfinite(vi) and len(targets) <= 6:  # au-delà, étiquettes illisibles : voir les tables
            ax.text(xi, vi + 0.6, f"{vi:.0f}", ha="center", fontsize=6.5)
ax.set_xticks(x, [short[m] for m in models], fontsize=7.5)
ax.set_ylabel("dégradation relative du mAP@50:95 (%)")
ax.set_title("Perte relative entre la source et chaque cible (plus bas = plus robuste)")
ax.grid(axis="x", visible=False)
ax.legend(fontsize=7.5, ncol=len(targets), loc="upper center", bbox_to_anchor=(0.5, -0.2))
save(fig, "fig3_degradation.png")

# 4. AP par classe : source, cible, dégradation
P = {(r["model"], r["domaine"], r["classe"]): r for r in PC}
cls_names = [CLASS_FR.get(c, str(c)) for c in sc["classes"]]
mat = np.array([[100 * (P[(m, "source", c)]["AP50_95"] - P.get((m, main, c), {}).get("AP50_95", np.nan)) / P[(m, "source", c)]["AP50_95"]
                 if P[(m, "source", c)]["AP50_95"] > 0.02 else np.nan for c in cls_names] for m in models])
fig, ax = plt.subplots(figsize=(1.6 + 0.95 * len(cls_names), 0.9 + 0.42 * len(models)))
im = ax.imshow(mat, cmap="Blues", vmin=0, vmax=max(40, np.nanmax(mat) if np.isfinite(mat).any() else 40), aspect="auto")
ax.set_xticks(range(len(cls_names)), cls_names, fontsize=8)
ax.set_yticks(range(len(models)), [short[m].replace("\n", " · ") for m in models], fontsize=8)
for i in range(mat.shape[0]):
    for j in range(mat.shape[1]):
        if np.isfinite(mat[i, j]):
            ax.text(j, i, f"{mat[i, j]:.0f}", ha="center", va="center", fontsize=8, color="white" if mat[i, j] > 0.6 * im.get_clim()[1] else INK)
ax.grid(False)
ax.set_title(f"Dégradation relative de l'AP par classe (%) — cible « {SPLIT_LABEL[main]} »")
save(fig, "fig4_ap_par_classe.png")

# 5. effet de l'augmentation
archs = [a for a in dict.fromkeys(m.split("__")[0] for m in models) if f"{a}__base" in models and f"{a}__aug" in models]
if archs:
    fig, axes = plt.subplots(1, len(archs), figsize=(5.4 * len(archs), 3.4), squeeze=False)
    for ax, a in zip(axes[0], archs):
        xs = np.arange(len(splits))
        for k, var in enumerate(["base", "aug"]):
            v = [R.get((f"{a}__{var}", s), {}).get("mAP50_95", np.nan) for s in splits]
            ax.bar(xs + (k - 0.5) * 0.38, v, 0.36, color=VAR_COLOR[var], label=VARIANT_LABEL[var])
            for xi, vi in zip(xs, v):
                if np.isfinite(vi):
                    ax.text(xi + (k - 0.5) * 0.38, vi + 0.005, f"{100 * vi:.1f}", ha="center", fontsize=7)
        ax.set_xticks(xs, [SPLIT_LABEL[s].replace(" (", "\n(").replace(", ", "\n") for s in splits], fontsize=7)
        ax.set_title(f"{MODEL_LABEL.get(a, a)} — mAP@50:95 (étiquettes en points)")
        ax.grid(axis="x", visible=False)
    axes[0][0].legend(fontsize=7.5)
    fig.tight_layout()
    save(fig, "fig5_augmentation.png")

# 6. moyenne par groupe (modèles pré-entraînés COCO)
zero = [m for m in models if "__" not in m and m in GROUP]
groups = [g for g in GROUP_ORDER if sum(GROUP[m] == g for m in zero) >= 1]
if len(zero) >= 3 and len(groups) >= 2:
    fig, ax = plt.subplots(figsize=(6.5, 3.3))
    xs = np.arange(len(targets))
    for k, g in enumerate(groups):
        ms = [m for m in zero if GROUP[m] == g]
        v = [np.nanmean([G.get((m, t), {}).get("degradation_%_mAP50_95", np.nan) for m in ms]) for t in targets]
        ax.bar(xs + (k - (len(groups) - 1) / 2) * 0.27, v, 0.25, color=GROUP_COLOR[g], label=f"{g} ({len(ms)} modèles)")
        for xi, vi in zip(xs, v):
            ax.text(xi + (k - (len(groups) - 1) / 2) * 0.27, vi + 0.5, f"{vi:.0f}", ha="center", fontsize=7)
    ax.set_xticks(xs, [SPLIT_LABEL[t].replace(" (", "\n(").replace(", ", "\n") for t in targets], fontsize=7.5)
    ax.set_ylabel("dégradation relative moyenne (%)")
    ax.set_title("Dégradation moyenne par groupe d'architectures (poids COCO, sans entraînement)")
    ax.grid(axis="x", visible=False)
    ax.legend(fontsize=7.5)
    save(fig, "fig6_groupes.png")

# 7. exemples qualitatifs : même scène, source et cible, trois modèles au plus
if ex:
    show = [m for m in models if m.endswith("__base")][:2] + [m for m in models if m.endswith("__aug")][:1]
    show = show or models[:3]
    idx = next((i for i, s in enumerate(ex["source"]) if 4 <= sum(1 for g in s["ignore"] if not g) <= 14), 0)
    fig, axes = plt.subplots(len(show), 2, figsize=(9, 2.5 * len(show)), squeeze=False)
    for i, m in enumerate(show):
        for j, s in enumerate(["source", main]):
            if idx >= len(ex[s]):
                continue
            smp = ex[s][idx]
            canvas = read_image(smp).copy()
            thr = R[(m, "source")]["seuil_confiance"]
            n = 0
            for r in load_preds(pred_root / m / f"{s}.json"):
                if r[0] == smp["id"] and r[5] >= thr:
                    cv2.rectangle(canvas, (int(r[1]), int(r[2])), (int(r[1] + r[3]), int(r[2] + r[4])), (235, 104, 52), max(2, canvas.shape[1] // 500))
                    n += 1
            axes[i, j].imshow(canvas)
            axes[i, j].axis("off")
            axes[i, j].set_title(f"{short[m].replace(chr(10), ' · ')} — {SPLIT_LABEL[s]} : {n} détections", fontsize=8, loc="center", fontweight="normal")
    fig.tight_layout()
    save(fig, "fig7_exemples.png")

# ---------------------------------------------------------------- synthèse lisible
def md_table(head, rows):
    return "\n".join(["| " + " | ".join(head) + " |", "|" + "---|" * len(head)] + ["| " + " | ".join(str(c) for c in r) + " |" for r in rows])


md = [f"# Résultats — {sc['title']}", "", f"Type de décalage : {sc['shift']}. Classes évaluées : {', '.join(cls_names)}.",
      "Images : " + ", ".join(f"{SPLIT_LABEL[s]} = {len(GT[s]['images'])}" for s in splits) + ".", "",
      "## Performance sur la source et sur la cible principale", "",
      md_table(["Modèle", "mAP@50 source", "mAP@50:95 source", f"mAP@50:95 {SPLIT_LABEL[main]}", "Écart", "Dégradation %", "Rappel source", "Rappel cible", "FPS"],
               [[label(m), R[(m, "source")]["mAP50"], R[(m, "source")]["mAP50_95"], G.get((m, main), {}).get("mAP50_95_cible", "–"),
                 G.get((m, main), {}).get("ecart_mAP50_95", "–"), G.get((m, main), {}).get("degradation_%_mAP50_95", "–"),
                 R[(m, "source")]["rappel"], R.get((m, main), {}).get("rappel", "–"), R[(m, "source")]["FPS"]] for m in models]), ""]
if len(targets) > 1:
    md += ["## Dégradation relative (%) du mAP@50:95 par cible", "",
           md_table(["Modèle"] + [SPLIT_LABEL[t] for t in targets],
                    [[label(m)] + [G.get((m, t), {}).get("degradation_%_mAP50_95", "–") for t in targets] for m in models]), ""]
if imp:
    md += ["## Effet de l'augmentation de données (témoin → augmentation)", "",
           md_table(["Architecture", "Domaine", "mAP@50:95 témoin", "mAP@50:95 augmentation", "Gain"],
                    [[r["architecture"], r["domaine_label"], r["mAP50_95_temoin"], r["mAP50_95_augmentation"], f"{r['gain_mAP50_95']:+.4f}"] for r in imp]), ""]
md += ["## AP@50:95 par classe (source → cible principale)", "",
       md_table(["Modèle"] + cls_names,
                [[label(m)] + [f"{P[(m, 'source', c)]['AP50_95']:.3f} → {P.get((m, main, c), {}).get('AP50_95', float('nan')):.3f}" for c in cls_names] for m in models]), "",
       "Seuil de confiance pour précision et rappel : fixé sur la source (meilleur F1), gelé sur les cibles.", ""]
(res / "RESULTATS.md").write_text("\n".join(md), encoding="utf-8")
print("écrit RESULTATS.md")
print("DONE analyze")
