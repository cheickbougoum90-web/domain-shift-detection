"""Lance l'étude par niveaux. Fonctionne sur PC (Windows, Linux), Google Colab et Kaggle ; reprend où il s'est arrêté.

    Niveau 1 (consigne de la note de cadrage) : un CNN et un Transformer affinés sur la source, évalués sur la source
              et les cibles sans adaptation, puis ré-entraînés avec augmentation de données.
    Niveau 2 : + les neuf détecteurs pré-entraînés COCO évalués tels quels (trois groupes d'architectures).
    Niveau 3 : + un détecteur à deux étapes (Faster R-CNN) affiné, pour avoir un modèle entraîné par groupe.

    python scripts/run.py --scenario cityscapes_foggy --level 1
    python scripts/run.py --scenario kitti_meteo --level 2            # scénario de secours, sans inscription
    python scripts/run.py --list                                       # scénarios et disponibilité des données
"""
import argparse
import os
import queue
import subprocess
import sys
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from dshift.scenarios import DEFAULT, SCENARIOS, available  # noqa: E402

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--scenario", default=DEFAULT, choices=list(SCENARIOS))
ap.add_argument("--level", type=int, default=1, choices=[1, 2, 3])
ap.add_argument("--cnn", default="yolov8m", choices=["yolov8s", "yolov8m", "retinanet_r50"])
ap.add_argument("--transformer", default="rtdetr_l", choices=["rtdetr_l"])
ap.add_argument("--two-stage", default="fasterrcnn_r50", choices=["fasterrcnn_r50"])
ap.add_argument("--epochs", type=int, default=30)
ap.add_argument("--imgsz", type=int, default=960)
ap.add_argument("--batch", type=int, default=4)
ap.add_argument("--n-train", type=int, default=None, help="limite le nombre d'images d'entraînement (essai rapide)")
ap.add_argument("--n-eval", type=int, default=1000)
ap.add_argument("--no-aug", action="store_true", help="n'entraîne pas la variante avec augmentation")
ap.add_argument("--skip-train", action="store_true")
ap.add_argument("--device", default=None)
ap.add_argument("--gpus", default="auto",
                help="nombre de GPU pour entraîner plusieurs modèles en même temps (un modèle par GPU) ; "
                     "« auto » : tous les GPU visibles ; 1 : entraînements l'un après l'autre")
ap.add_argument("--list", action="store_true")
args = ap.parse_args()

if args.list:
    for name, sc in SCENARIOS.items():
        ok, msg = available(name)
        print(f"{'[prêt]   ' if ok else '[absent] '} {name:24s} {sc['title']}\n           données : {sc['needs']}" + ("" if ok else f"\n           {msg}"))
    sys.exit(0)

ok, msg = available(args.scenario)
if not ok:
    alt = [n for n in SCENARIOS if available(n)[0]]
    sys.exit(f"Scénario « {args.scenario} » inutilisable : {msg}\nScénarios utilisables maintenant : {', '.join(alt) or 'aucun'}")

env = dict(os.environ, PYTHONUTF8="1")
if args.device:
    env["DSHIFT_DEVICE"] = args.device
py = sys.executable
variants = ["base"] if args.no_aug else ["base", "aug"]
archs = [args.cnn, args.transformer] + ([args.two_stage] if args.level >= 3 else [])


def gpu_count() -> int:
    if args.gpus != "auto":
        return max(1, int(args.gpus))
    if args.device and not args.device.startswith("cuda") or ":" in (args.device or ""):
        return 1
    try:
        import torch

        return max(1, torch.cuda.device_count())
    except ImportError:
        return 1


def run_step(name, cmd, step_env, prefix=""):
    """Exécute une étape ; renvoie le code de sortie (0 si le marqueur DONE a été vu)."""
    print(f"[run] {prefix}{name} : {' '.join(cmd[1:])}", flush=True)
    t0 = time.time()
    done = False
    p = subprocess.Popen(cmd, cwd=ROOT, env=step_env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                         encoding="utf-8", errors="replace")
    for line in p.stdout:
        sys.stdout.write(prefix + line if prefix else line)
        done = done or line.startswith("DONE") or "rien à faire" in line
    code = p.wait()
    if code != 0 and done:  # plantage à la fermeture de Python (CUDA sous Windows) après la fin réelle de l'étape
        code = 0
    print(f"[run] {prefix}{name} : terminé en {(time.time() - t0) / 60:.1f} min (code {code})", flush=True)
    return code


def train_cmd(arch, v, extra=()):
    cmd = [py, "scripts/train.py", "--scenario", args.scenario, "--arch", arch, "--variant", v, "--epochs", str(args.epochs),
           "--imgsz", str(args.imgsz), "--batch", str(args.batch), *extra]
    if args.n_train:
        cmd += ["--n-train", str(args.n_train)]
    return cmd


t_all = time.time()
if not args.skip_train:
    n_gpu = min(gpu_count(), len(archs) * len(variants))
    if n_gpu <= 1:
        for arch in archs:
            for v in variants:
                if run_step(f"entraînement {arch} ({v})", train_cmd(arch, v), env):
                    sys.exit(f"[run] échec de l'étape « entraînement {arch} ({v}) »")
    else:
        # Plusieurs GPU : chaque GPU entraîne un modèle à la fois, en même temps que les autres.
        # Les jeux d'entraînement préparés sont partagés : on les écrit d'abord, une seule fois, pour éviter les conflits.
        print(f"[run] {n_gpu} GPU : entraînements en parallèle, un modèle par GPU", flush=True)
        for v in variants:
            if run_step(f"préparation ({v})", train_cmd(archs[0], v, ["--prepare-only"]), env):
                sys.exit(f"[run] échec de la préparation ({v})")
        # file de tâches (modèle, variante), les plus longues d'abord : chaque GPU libre prend la suivante
        slow = {"rtdetr_l": 0, "fasterrcnn_r50": 1, "retinanet_r50": 1}
        todo = queue.Queue()
        for arch in sorted(archs, key=lambda a: slow.get(a, 2)):
            for v in variants:
                todo.put((arch, v))
        failed = []

        def worker(gpu):
            step_env = dict(env, DSHIFT_DEVICE=f"cuda:{gpu}") if env.get("DSHIFT_DEVICE", "cuda") != "cpu" else env
            while True:
                try:
                    arch, v = todo.get_nowait()
                except queue.Empty:
                    return
                if run_step(f"entraînement {arch} ({v})", train_cmd(arch, v), step_env, prefix=f"[GPU {gpu}] "):
                    failed.append(f"{arch} ({v})")

        threads = [threading.Thread(target=worker, args=(g,)) for g in range(n_gpu)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        if failed:
            sys.exit(f"[run] échec des entraînements : {', '.join(failed)}")

coco = ["all", "rtdetr_l"] if args.level >= 2 else [args.cnn, args.transformer]
for name, cmd in [("évaluation", [py, "scripts/evaluate.py", "--scenario", args.scenario, "--n-eval", str(args.n_eval), "--coco", *coco]),
                  ("analyse", [py, "scripts/analyze.py", "--scenario", args.scenario])]:
    if run_step(name, cmd, env):
        sys.exit(f"[run] échec de l'étape « {name} »")
from dshift.paths import results_dir  # noqa: E402

print(f"[run] terminé en {(time.time() - t_all) / 60:.1f} min. Résultats : {results_dir(args.scenario)}")
