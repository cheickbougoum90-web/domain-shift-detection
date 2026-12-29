"""Génère les carnets Kaggle de chaque scénario (python notebooks/build_notebooks.py)."""
import json
from pathlib import Path

HERE = Path(__file__).parent


def md(text):
    return {"cell_type": "markdown", "metadata": {}, "source": text.strip("\n").splitlines(keepends=True)}


def code(text):
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
            "source": text.strip("\n").splitlines(keepends=True)}


def notebook(scenario, title, data_md, data_code, extra_setup=""):
    cells = [
        md(f"""
# {title}

Carnet Kaggle de l'étude « Généralisation des détecteurs CNN et Transformer face au changement de domaine »
(BOUGOUM Cheick Abdoul Aziz, SISSAO Grace Magdala Wendyam). Scénario : **`{scenario}`**.

**Avant de lancer**, dans le panneau de droite *Settings* :
- *Accelerator* : **GPU T4 x2** ou **GPU P100** ;
- *Internet* : **activé** (compte vérifié par téléphone) ;
- *Add data → Upload* : déposer `domain-shift-detection.zip` (le projet), sauf si `REPO_URL` est renseigné.

**Déroulement en deux phases** (même protocole, l'une après l'autre) :
- **Phase A — sans augmentation** : YOLOv8-M et RT-DETR-L affinés sur la source, évalués sur la source et les
  cibles. C'est le premier livrable.
- **Phase B — avec augmentation** : les mêmes modèles ré-entraînés avec augmentation de données, à budget égal ;
  l'analyse compare alors les deux variantes (gain, écart source − cible).

**Modes** : `eclair` (2 à 5 min, vérifie que tout s'exécute), `mesure` (une époque complète par modèle, pour estimer
la durée réelle), `complet` (la vraie campagne).

Pour une longue exécution, régler les paramètres de l'étape 4 puis *Save Version → Save & Run All (Commit)* :
Kaggle exécute le carnet en arrière-plan (12 h au plus) et conserve le dossier `/kaggle/working` dans l'onglet
*Output* de la version.
"""),
        md("## 1. Récupérer le projet et installer les dépendances"),
        code("""
import os, sys, glob, zipfile, subprocess, time, shutil
from pathlib import Path

REPO_URL = ""   # exemple : "https://github.com/<compte>/domain-shift-detection.git" (dépôt privé : utiliser l'archive)

WORK = Path("/kaggle/working") if Path("/kaggle/working").exists() else Path.cwd()
PROJECT = WORK / "domain-shift-detection"
if not (PROJECT / "scripts" / "run.py").exists():
    if REPO_URL:
        subprocess.run(["git", "clone", "--depth", "1", REPO_URL, str(PROJECT)], check=True)
    else:
        found = glob.glob("/kaggle/input/**/domain-shift-detection*.zip", recursive=True)
        dirs = [Path(p).parent.parent for p in glob.glob("/kaggle/input/**/scripts/run.py", recursive=True)]
        if found:
            zipfile.ZipFile(found[0]).extractall(WORK)
        elif dirs:                       # Kaggle décompresse parfois l'archive déposée
            shutil.copytree(dirs[0], PROJECT)
        else:
            raise SystemExit("Projet introuvable : déposer domain-shift-detection.zip (Add data → Upload) ou renseigner REPO_URL")
os.chdir(PROJECT)
# poids et code tiers à un emplacement fixe, quel que soit le mode (éclair, mesure, complet)
os.environ["DSHIFT_WEIGHTS"] = str(WORK / "weights")
os.environ["DSHIFT_THIRD_PARTY"] = str(WORK / "third_party")
print("Projet :", PROJECT)
!pip -q install -r requirements.txt
"""),
        md(f"## 2. Données\n\n{data_md}"),
        code(data_code),
        md("## 3. Poids pré-entraînés et vérification de l'installation"),
        code(f"""
!python scripts/setup_data.py --minimal{extra_setup}
!python scripts/check_install.py
"""),
        md("""
## 4. Paramètres

Avec **deux GPU** (Kaggle *GPU T4 x2*), les entraînements se font automatiquement deux par deux, un par GPU.

`PHASE = "AB"` (recommandé avec deux GPU) : les deux phases dans la même session ; le Transformer, plus lent,
s'entraîne en même temps sur les deux GPU (témoin et augmentation), puis le CNN.
`PHASE = "A"` : sans augmentation. `PHASE = "B"` : ajoute la variante avec augmentation (les modèles de la phase A
déjà présents ne sont pas ré-entraînés).

Si la phase B se fait dans une **autre session** que la phase A, déposer d'abord la sauvegarde de la phase A
(`sauvegarde_<scénario>_phaseA.zip`, produite à l'étape 8) avec *Add data → Upload* : elle est restaurée
automatiquement ci-dessous.
"""),
        code(f"""
SCENARIO = "{scenario}"
MODE = "eclair"        # "eclair", "mesure" ou "complet"
PHASE = "AB"           # "AB" : les deux phases ensemble (deux GPU) ; "A" : sans augmentation ; "B" : avec augmentation
EPOCHS, IMGSZ, BATCH = 30, 960, 4     # protocole du document des décisions ; si mémoire GPU insuffisante : IMGSZ=800, BATCH=2

OUT = WORK / {{"eclair": "outputs_test", "mesure": "outputs_mesure", "complet": "outputs"}}[MODE]
os.environ["DSHIFT_OUT"] = str(OUT)
OUT.mkdir(parents=True, exist_ok=True)

# restauration d'une sauvegarde déposée (phase A faite dans une session précédente)
if MODE == "complet":
    for z in sorted(glob.glob(f"/kaggle/input/**/sauvegarde_{{SCENARIO}}_phase*.zip", recursive=True)):
        if "eclair" in z:
            continue                      # jamais les modèles du test éclair dans les vrais résultats
        print("restauration :", z)
        zipfile.ZipFile(z).extractall(OUT)
!python scripts/run.py --list
"""),
        md("""
## 5. Mode `mesure` (facultatif) : estimer la durée réelle

Une époque complète de chaque modèle, sur toutes les images d'entraînement. L'estimation affichée sert à choisir
`EPOCHS` pour que chaque phase tienne dans une session Kaggle (12 h). Ne fait rien dans les autres modes.
"""),
        code("""
if MODE == "mesure":
    dur = {}
    for arch in ["yolov8m", "rtdetr_l"]:
        t0 = time.time()
        subprocess.run([sys.executable, "scripts/train.py", "--scenario", SCENARIO, "--arch", arch, "--variant", "base",
                        "--epochs", "1", "--imgsz", str(IMGSZ), "--batch", str(BATCH)], check=True)
        dur[arch] = time.time() - t0
        print(f"{arch} : {dur[arch] / 60:.1f} min pour une époque (préparation des images comprise)")
    import torch
    n_gpu = torch.cuda.device_count()
    t_y, t_r = dur["yolov8m"], dur["rtdetr_l"]
    if n_gpu >= 2:   # un modèle par GPU, le plus lent d'abord
        cases = {"A seule": max(t_y, t_r), "B seule": max(t_y, t_r), "A + B ensemble (PHASE = 'AB')": t_r + t_y}
    else:
        cases = {"A seule": t_y + t_r, "B seule": t_y + t_r, "A + B ensemble (PHASE = 'AB')": 2 * (t_y + t_r)}
    print(f"\\n{n_gpu} GPU. Estimations hors évaluation (≈ 20-30 min en plus), pour {EPOCHS} époques :")
    for k, per_epoch in cases.items():
        print(f"  {k:32s} ≈ {per_epoch * EPOCHS / 3600:.1f} h   — pour tenir en 11 h : EPOCHS ≤ {int(11 * 3600 / per_epoch)}")
    print("(estimation pessimiste : la préparation des images est comptée dans chaque époque mesurée ;"
          " deux entraînements simultanés se partagent le processeur et peuvent être un peu plus lents)")
"""),
        md("## 6. Lancer la phase choisie"),
        code("""
if MODE != "mesure":
    opts = "--epochs 1 --imgsz 320 --batch 4 --n-train 16 --n-eval 6" if MODE == "eclair" else \\
           f"--epochs {EPOCHS} --imgsz {IMGSZ} --batch {BATCH}"
    no_aug = "--no-aug" if PHASE == "A" else ""   # "B" et "AB" : témoin (s'il manque) + augmentation
    !python scripts/run.py --scenario {SCENARIO} --level 1 {opts} {no_aug}
"""),
        md("## 7. Résultats"),
        code("""
sys.path.insert(0, str(PROJECT))
from IPython.display import Markdown, Image, display
res = OUT / "results" / SCENARIO
if (res / "RESULTATS.md").exists():
    display(Markdown((res / "RESULTATS.md").read_text(encoding="utf-8")))
    for f in sorted((res / "figures").glob("*.png")):
        display(Image(filename=str(f), width=950))
else:
    print("Pas encore de résultats pour", SCENARIO)
"""),
        md("""
## 8. Sauvegarder

Deux archives dans `/kaggle/working` (onglet *Output*, ou panneau de droite → *Output* pour les télécharger) :
- `resultats_<scénario>_phaseX.zip` : synthèse, tables, figures — **à m'envoyer** ;
- `sauvegarde_<scénario>_phaseX.zip` : résultats et poids affinés, pour reprendre dans une autre session ou
  évaluer plus tard sans ré-entraîner.
"""),
        code("""
if MODE != "mesure" and (OUT / "results" / SCENARIO).exists():
    tag = f"{SCENARIO}_phase{PHASE}" + ("_eclair" if MODE == "eclair" else "")
    r = shutil.make_archive(str(WORK / f"resultats_{tag}"), "zip", root_dir=OUT / "results" / SCENARIO,
                            base_dir=".")
    with zipfile.ZipFile(WORK / f"sauvegarde_{tag}.zip", "w", zipfile.ZIP_DEFLATED) as z:
        for sub in [f"finetuned/{SCENARIO}", f"results/{SCENARIO}"]:
            for p in (OUT / sub).rglob("*"):
                if p.is_file() and p.name != "best.pt":   # last.pt gardé : reprise possible
                    z.write(p, p.relative_to(OUT))
    for f in [r, WORK / f"sauvegarde_{tag}.zip"]:
        print(f, f"{Path(f).stat().st_size / 2**20:.0f} Mo")
"""),
    ]
    for k, c in enumerate(cells):
        c["id"] = f"cell-{k:02d}"
    return {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                                         "language_info": {"name": "python"}},
            "nbformat": 4, "nbformat_minor": 5}


KITTI_MD = """
KITTI est téléchargé automatiquement à l'étape 3 (≈ 400 Mo, sans inscription). Les domaines cibles (brouillard,
pluie, sous-exposition) sont produits par le code à partir des images de validation : rien d'autre à fournir.
"""
KITTI_CODE = """
print("KITTI : téléchargé à l'étape suivante, rien à faire ici.")
"""

CITY_MD = """
Cityscapes et Foggy Cityscapes sont téléchargés **depuis le site officiel**, dans ce carnet. Il faut un compte
validé sur cityscapes-dataset.com, déclaré dans Kaggle sans jamais l'écrire dans le carnet :
*Add-ons → Secrets* → ajouter `CITYSCAPES_USER` (identifiant) et `CITYSCAPES_PASS` (mot de passe), puis cocher
les deux secrets pour ce carnet.

Seules les parties utiles sont gardées (≈ 11 Go) : annotations et images `train` et `val`, brouillard `val`.
Si le serveur le permet, seules ces parties sont transférées. Les données sont rangées dans `/tmp`, qui n'est pas
conservé : chaque nouvelle session les télécharge de nouveau (relancer la cellule après une coupure reprend où elle
s'était arrêtée).
"""
CITY_CODE = """
CITY = Path("/tmp/cityscapes")
!python scripts/get_cityscapes.py --dest {CITY} --tmp /tmp/cityscapes_zips
os.environ["CITYSCAPES_DIR"] = str(CITY)
os.environ["FOGGY_CITYSCAPES_DIR"] = str(CITY)
"""

if __name__ == "__main__":
    for name, nb in {
        "kitti_meteo_kaggle.ipynb": notebook("kitti_meteo", "KITTI : temps clair → intempéries simulées", KITTI_MD, KITTI_CODE),
        "cityscapes_foggy_kaggle.ipynb": notebook("cityscapes_foggy", "Cityscapes : temps clair → Foggy Cityscapes",
                                                  CITY_MD, CITY_CODE),
    }.items():
        (HERE / name).write_text(json.dumps(nb, ensure_ascii=False, indent=1), encoding="utf-8")
        print("écrit :", HERE / name)
