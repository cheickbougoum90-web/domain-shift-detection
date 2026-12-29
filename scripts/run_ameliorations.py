"""Enchaîne toutes les améliorations en une seule commande (à lancer puis laisser tourner).

    python scripts/run_ameliorations.py                  # option B : modèles « météo » entraînés 15 époques depuis COCO
    python scripts/run_ameliorations.py --etapes severites qualite      # seulement certaines étapes

Étapes, dans l'ordre :
    severites  évaluation des modèles de la phase A sur brouillard, pluie et nuit, sévérités 1 à 5
    meteo      entraînement de YOLOv8-M et RT-DETR-L avec la météo simulée (même recette que la phase A :
               15 époques depuis les poids COCO, 960 px, lots de 4, graine 0 ; une image sur deux perturbée)
    eval       évaluation des modèles « météo » sur les mêmes domaines, analyse et figures
    qualite    PSNR et SSIM de la simulation (processeur)

Tout est journalisé dans <sorties>/ameliorations.log. Une interruption (coupure, mise en veille) n'est pas grave :
relancer la même commande reprend là où le calcul s'était arrêté.
"""
import argparse
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from dshift.config import OUT, WEIGHTS  # noqa: E402

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--etapes", nargs="+", default=["severites", "meteo", "eval", "qualite"],
                choices=["severites", "meteo", "eval", "qualite"])
ap.add_argument("--epochs", type=int, default=15)
ap.add_argument("--imgsz", type=int, default=960)
ap.add_argument("--batch", type=int, default=4)
ap.add_argument("--n-eval", type=int, default=1000)
ap.add_argument("--n-train", type=int, default=None, help="essai rapide uniquement")
ap.add_argument("--n-qualite", type=int, default=200)
args = ap.parse_args()

OUT.mkdir(parents=True, exist_ok=True)
LOG = OUT / "ameliorations.log"
py = sys.executable


def log(msg):
    line = f"[{datetime.now():%H:%M:%S}] {msg}"
    print(line, flush=True)
    with LOG.open("a", encoding="utf-8") as f:
        f.write(line + "\n")


def run(name, cmd):
    log(f"=== {name} : {' '.join(cmd[1:])}")
    t0 = time.time()
    done = False
    with LOG.open("a", encoding="utf-8") as f:
        p = subprocess.Popen(cmd, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                             encoding="utf-8", errors="replace")
        for line in p.stdout:
            sys.stdout.write(line)
            f.write(line)
            done = done or line.startswith("DONE") or "rien à faire" in line or "Résultats dans" in line \
                or line.startswith("écrit ") or line.startswith("figure sev_courbes")
        code = p.wait()
    if code != 0 and done:  # plantage de fermeture de Python sous Windows après la fin réelle de l'étape
        code = 0
    log(f"=== {name} : terminé en {(time.time() - t0) / 60:.1f} min (code {code})")
    if code != 0:
        log(f"ÉCHEC de l'étape « {name} ». Relancer la même commande pour reprendre.")
        sys.exit(code)


log(f"Démarrage des améliorations : {', '.join(args.etapes)} (journal : {LOG})")
base = OUT / "finetuned" / "kitti_meteo"
if any(e in args.etapes for e in ("severites", "eval")):
    missing = [a for a in ("yolov8m", "rtdetr_l") if not (base / f"{a}__base.pt").exists()]
    if missing:
        log(f"Poids de la phase A absents dans {base} : {missing}. Décompresser sauvegarde_kitti_meteo_phaseA.zip "
            "dans le dossier outputs.")
        sys.exit(1)
if "meteo" in args.etapes and not all((WEIGHTS / w).exists() for w in ("yolov8m.pt", "rtdetr-l.pt")):
    run("téléchargement des poids COCO", [py, "scripts/setup_data.py", "--minimal"])

ev = [py, "scripts/evaluate.py", "--scenario", "kitti_meteo_severites", "--n-eval", str(args.n_eval)]
post = [("analyse", [py, "scripts/analyze.py", "--scenario", "kitti_meteo_severites"]),
        ("figures", [py, "scripts/figures_severites.py"])]
if "severites" in args.etapes:
    run("évaluation des sévérités (modèles de la phase A)", ev)
    for name, cmd in post:
        run(name, cmd)
if "meteo" in args.etapes:
    for arch in ("yolov8m", "rtdetr_l"):
        cmd = [py, "scripts/train.py", "--scenario", "kitti_meteo", "--arch", arch, "--variant", "meteo", "--from-coco",
               "--epochs", str(args.epochs), "--imgsz", str(args.imgsz), "--batch", str(args.batch)]
        if args.n_train:
            cmd += ["--n-train", str(args.n_train)]
        run(f"entraînement {arch} (météo)", cmd)
if "eval" in args.etapes:
    run("évaluation des modèles « météo »", ev)
    for name, cmd in post:
        run(name, cmd)
if "qualite" in args.etapes:
    run("PSNR et SSIM", [py, "scripts/qualite_simulation.py", "--n", str(args.n_qualite)])
log(f"Tout est terminé. Figures : {OUT / 'results' / 'kitti_meteo_severites' / 'figures'} ; "
    f"qualité : {OUT / 'qualite_simulation'}")
print("DONE ameliorations")
