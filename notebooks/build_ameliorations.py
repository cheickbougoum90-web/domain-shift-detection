"""Génère notebooks/ameliorations_kaggle.ipynb (python notebooks/build_ameliorations.py)."""
import json
from pathlib import Path

HERE = Path(__file__).parent


def md(t):
    return {"cell_type": "markdown", "metadata": {}, "source": t.strip("\n").splitlines(keepends=True)}


def code(t):
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
            "source": t.strip("\n").splitlines(keepends=True)}


cells = [
    md("""
# Améliorations : sévérités 1 à 5 et modèles robustes à la météo simulée

**Avant de lancer** (panneau *Settings*) : *Accelerator* **GPU P100** (un seul GPU suffit), *Internet* activé.
*Add data → Upload* : déposer **le nouveau `domain-shift-detection.zip`** et **`sauvegarde_kitti_meteo_phaseA.zip`**
(poids de la phase A).

Deux étapes, dans l'ordre :
1. **Sévérités** (≈ 50 min) : les modèles de la phase A évalués sur brouillard, pluie et nuit, sévérités 1 à 5.
2. **Météo** (≈ 7 h 30 d'entraînement + 50 min d'évaluation) : YOLOv8-M et RT-DETR-L ré-entraînés 15 époques depuis COCO
   (même recette que la phase A) avec brouillard, pluie et nuit simulés (sévérités 1 à 5, une image sur deux).

Pour tout faire d'un coup : *Save Version → Save & Run All (Commit)* (≈ 9 h, sous la limite de 12 h). Les archives finales sont dans l'onglet
*Output*. Si la session s'arrête, redéposer l'archive `sauvegarde_ameliorations.zip` produite : tout reprend où c'était.
"""),
    code("""
import os, sys, glob, zipfile, subprocess, shutil
from pathlib import Path

WORK = Path("/kaggle/working") if Path("/kaggle/working").exists() else Path.cwd()
PROJECT = WORK / "domain-shift-detection"
if PROJECT.exists():
    shutil.rmtree(PROJECT)            # toujours repartir du code déposé (évite d'exécuter une ancienne version)
found = glob.glob("/kaggle/input/**/domain-shift-detection*.zip", recursive=True)
dirs = [Path(p).parent.parent for p in glob.glob("/kaggle/input/**/scripts/figures_severites.py", recursive=True)]
if found:
    zipfile.ZipFile(found[0]).extractall(WORK)
elif dirs:
    shutil.copytree(dirs[0], PROJECT)
else:
    raise SystemExit("Nouveau domain-shift-detection.zip introuvable (il doit contenir scripts/figures_severites.py)")
os.chdir(PROJECT)
os.environ["DSHIFT_WEIGHTS"] = str(WORK / "weights")
os.environ["DSHIFT_THIRD_PARTY"] = str(WORK / "third_party")
OUT = WORK / "outputs"
os.environ["DSHIFT_OUT"] = str(OUT)
!pip -q install -r requirements.txt
!python scripts/setup_data.py --minimal
"""),
    md("## Restauration des poids de la phase A (et d'une éventuelle sauvegarde précédente)"),
    code("""
OUT.mkdir(parents=True, exist_ok=True)
for z in glob.glob("/kaggle/input/**/sauvegarde_*.zip", recursive=True):
    if "eclair" not in z:
        print("décompression :", z); zipfile.ZipFile(z).extractall(OUT)
for d in glob.glob("/kaggle/input/**/finetuned", recursive=True):   # Kaggle décompresse parfois lui-même
    print("copie :", d); shutil.copytree(d, OUT / "finetuned", dirs_exist_ok=True)
    res = Path(d).parent / "results"
    if res.exists():
        shutil.copytree(res, OUT / "results", dirs_exist_ok=True)
w = OUT / "finetuned" / "kitti_meteo"
print(sorted(p.name for p in w.glob("*")) if w.exists() else "AUCUN POIDS : déposer sauvegarde_kitti_meteo_phaseA.zip")
assert (w / "yolov8m__base.pt").exists() and (w / "rtdetr_l__base.pt").exists(), "poids de la phase A introuvables"
"""),
    md("## Paramètres"),
    code("""
ETAPES = ["severites", "meteo"]   # ["severites"] pour ne faire que l'étape 1
EPOCHS_METEO = 15               # option B : même budget que la phase A, depuis les poids COCO
IMGSZ, BATCH = 960, 4             # mêmes réglages que la phase A
N_EVAL = 1000                     # mêmes 1 000 images de test que la phase A
"""),
    md("## Étape 1 — sévérités 1 à 5 (modèles de la phase A)"),
    code("""
if "severites" in ETAPES:
    !python scripts/evaluate.py --scenario kitti_meteo_severites --n-eval {N_EVAL}
    !python scripts/analyze.py --scenario kitti_meteo_severites
    !python scripts/figures_severites.py
"""),
    md("## Étape 2 — modèles robustes : ré-entraînement avec la météo simulée"),
    code("""
if "meteo" in ETAPES:
    for arch in ["yolov8m", "rtdetr_l"]:
        !python scripts/train.py --scenario kitti_meteo --arch {arch} --variant meteo --from-coco --epochs {EPOCHS_METEO} --imgsz {IMGSZ} --batch {BATCH}
    !python scripts/evaluate.py --scenario kitti_meteo_severites --n-eval {N_EVAL}
    !python scripts/analyze.py --scenario kitti_meteo_severites
    !python scripts/figures_severites.py
"""),
    md("""
## Réalisme de la simulation (KID et CLIP, images non appariées)

Ajouter au carnet le jeu Kaggle **BDD100K scenario classification** (*Add data*), puis lancer la première cellule :
elle affiche ses dossiers. Renseigner ensuite `REEL` avec le dossier de chaque condition (≈ 15 min, le GPU n'est pas
indispensable). Laisser `REEL = {}` pour sauter cette partie.
"""),
    code("""
for d in sorted(glob.glob("/kaggle/input/*/**/", recursive=True))[:60]:
    n = len([f for f in os.listdir(d) if f.lower().endswith((".jpg", ".png"))])
    if n:
        print(f"{n:6d} images  {d}")
"""),
    code("""
REEL = {}   # exemple : {"clair": "/kaggle/input/.../clear", "nuit": "/kaggle/input/.../night",
            #            "pluie": "/kaggle/input/.../rainy", "brouillard": "/kaggle/input/.../foggy"}
if REEL:
    from IPython.display import Image, display
    os.environ["HF_HUB_DISABLE_XET"] = "1"
    reel = " ".join(f'{k}="{v}"' for k, v in REEL.items())
    !python scripts/qualite_simulation.py --n 300
    !python scripts/realisme_simulation.py --n 300 --reel {reel} --clip
    for f in sorted((OUT / "qualite_simulation").glob("*.png")):
        print(f.name); display(Image(filename=str(f), width=950))
"""),
    md("## Résultats et sauvegarde"),
    code("""
from IPython.display import Image, display
fig = OUT / "results" / "kitti_meteo_severites" / "figures"
for f in sorted(fig.glob("sev_*.png")):
    print(f.name); display(Image(filename=str(f), width=950))
(OUT / "results" / "kitti_meteo_severites").mkdir(parents=True, exist_ok=True)
q = OUT / "qualite_simulation"
if q.exists():
    shutil.copytree(q, OUT / "results" / "kitti_meteo_severites" / "qualite_simulation", dirs_exist_ok=True)
r = shutil.make_archive(str(WORK / "resultats_ameliorations"), "zip", root_dir=OUT / "results" / "kitti_meteo_severites")
with zipfile.ZipFile(WORK / "sauvegarde_ameliorations.zip", "w", zipfile.ZIP_DEFLATED) as z:
    for sub in ["finetuned/kitti_meteo", "results/kitti_meteo_severites"]:
        for p in (OUT / sub).rglob("*"):
            if p.is_file() and p.name != "best.pt":
                z.write(p, p.relative_to(OUT))
for f in [r, WORK / "sauvegarde_ameliorations.zip"]:
    print(f, f"{Path(f).stat().st_size / 2**20:.0f} Mo")
"""),
]
for k, c in enumerate(cells):
    c["id"] = f"cell-{k:02d}"
nb = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                                   "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}
(HERE / "ameliorations_kaggle.ipynb").write_text(json.dumps(nb, ensure_ascii=False, indent=1), encoding="utf-8")
print("écrit", HERE / "ameliorations_kaggle.ipynb")
