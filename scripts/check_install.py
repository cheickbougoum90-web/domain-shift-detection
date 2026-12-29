"""Vérifie l'installation en une minute : périphérique, scénarios utilisables, puis chaque modèle sur une image.

    python scripts/check_install.py            # modèles du niveau 1
    python scripts/check_install.py --all      # les neuf modèles pré-entraînés + RT-DETR-L
"""
import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import torch

from dshift.config import MODELS, ON_COLAB, ON_KAGGLE, OUT, DATA
from dshift.datasets import read_image
from dshift.scenarios import SCENARIOS, available, load_split

ap = argparse.ArgumentParser()
ap.add_argument("--all", action="store_true")
args = ap.parse_args()
from dshift.models import DEVICE, load_detector  # noqa: E402

where = "Kaggle" if ON_KAGGLE else "Google Colab" if ON_COLAB else "machine locale"
print(f"Environnement : {where} — PyTorch {torch.__version__} — périphérique : {DEVICE}")
if DEVICE.startswith("cuda"):
    print("  GPU :", torch.cuda.get_device_name(0), f"— {torch.cuda.get_device_properties(0).total_memory / 2**30:.1f} Go")
print(f"  données : {DATA}\n  sorties : {OUT}")
usable = []
for name, sc in SCENARIOS.items():
    ok, msg = available(name)
    usable += [name] if ok else []
    print(f"  {'[prêt]   ' if ok else '[absent] '} {name:24s} {sc['title']}")
if not usable:
    sys.exit("Aucun scénario utilisable : lancer `python scripts/setup_data.py` (KITTI se télécharge sans inscription).")
img = read_image(load_split(usable[0], "source", 1)[0])
for m in (MODELS + ["rtdetr_l"]) if args.all else ["yolov8m", "rtdetr_l"]:
    t0 = time.time()
    try:
        d = load_detector(m)
        _, scores, _ = d.predict(img)
        print(f"  {m:16s} OK — {int((scores > 0.3).sum())} détections (score > 0,3), {d.n_params() / 1e6:.1f} M paramètres, {time.time() - t0:.1f} s")
        del d
    except Exception as e:  # noqa: BLE001
        print(f"  {m:16s} ÉCHEC — {type(e).__name__}: {str(e).splitlines()[0][:150]}")
print(f"Scénarios utilisables : {', '.join(usable)}. Lancer par exemple : python scripts/run.py --scenario {usable[0]} --level 1")
