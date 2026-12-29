"""Évalue des modèles sur le domaine source et sur chaque domaine cible d'un scénario, SANS adaptation.

    python scripts/evaluate.py --scenario cityscapes_foggy                 # modèles affinés disponibles
    python scripts/evaluate.py --scenario cityscapes_foggy --coco yolov8m rtdetr_l
    python scripts/evaluate.py --scenario cityscapes_foggy --coco all      # les neuf détecteurs pré-entraînés COCO

Les prédictions sont mises en cache (une relance ne recalcule que ce qui manque) ; la latence est mesurée sur le
domaine source, lot de 1, bout en bout.
"""
import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import torch

from dshift.config import MODELS, set_seed
from dshift.datasets import read_image, to_coco
from dshift.evaluation import save_preds
from dshift.paths import finetuned_models, pred_path, results_dir
from dshift.scenarios import SCENARIOS, load_split

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--scenario", required=True, choices=list(SCENARIOS))
ap.add_argument("--coco", nargs="*", default=[], help="modèles pré-entraînés COCO à évaluer tels quels ('all' = les neuf)")
ap.add_argument("--no-finetuned", action="store_true")
ap.add_argument("--n-eval", type=int, default=1000, help="nombre maximal d'images par domaine")
args = ap.parse_args()
set_seed()
torch.set_num_threads(4)
sc = SCENARIOS[args.scenario]
res = results_dir(args.scenario)
(res / "gt").mkdir(parents=True, exist_ok=True)

splits = {"source": load_split(args.scenario, "source", args.n_eval)}
for t in sc["targets"]:
    splits[t] = load_split(args.scenario, t, args.n_eval)
for name, samples in splits.items():
    gt, _ = to_coco(samples, sc["classes"])
    (res / "gt" / f"{name}.json").write_text(json.dumps(gt), encoding="utf-8")
print(f"[évaluation] {args.scenario} : " + ", ".join(f"{k} = {len(v)} images" for k, v in splits.items()), flush=True)

ft = {} if args.no_finetuned else finetuned_models(args.scenario)
coco = list(dict.fromkeys(m for c in args.coco for m in (MODELS if c == "all" else [c])))
jobs = [(m, None, None) for m in coco] + [(m, info["weights"], info["imgsz"]) for m, info in ft.items()]
if not jobs:
    sys.exit("Aucun modèle à évaluer : entraîner d'abord (scripts/train.py) ou passer --coco.")

from dshift.models import DEVICE, load_detector  # noqa: E402

timing_file = res / "timing.json"
timing = json.loads(timing_file.read_text(encoding="utf-8")) if timing_file.exists() else {}
for model_id, weights, imgsz in jobs:
    todo = [s for s in splits if not pred_path(args.scenario, model_id, s).exists()]
    if not todo and model_id in timing:
        continue
    t0 = time.time()
    try:
        det = load_detector(model_id, weights, imgsz)
    except Exception as e:  # noqa: BLE001 — dépendance ou poids absents : on continue avec les autres modèles
        print(f"[évaluation] {model_id} ignoré ({type(e).__name__}: {str(e).splitlines()[0][:120]})", flush=True)
        continue
    for split in todo:
        rows = []
        for s in splits[split]:
            boxes, scores, cls = det.predict(read_image(s))
            rows += [[s["id"], round(float(b[0]), 2), round(float(b[1]), 2), round(float(b[2] - b[0]), 2), round(float(b[3] - b[1]), 2),
                      round(float(sc_), 4), int(c)] for b, sc_, c in zip(boxes, scores, cls)]
        save_preds(pred_path(args.scenario, model_id, split), rows)
    # latence : images source déjà lues, échauffement exclu
    imgs = [read_image(s) for s in splits["source"][:40]]
    lat = []
    for k, im in enumerate(imgs):
        if DEVICE.startswith("cuda"):
            torch.cuda.synchronize()
        t = time.perf_counter()
        det.predict(im)
        if DEVICE.startswith("cuda"):
            torch.cuda.synchronize()
        if k >= 5:
            lat.append(time.perf_counter() - t)
    timing[model_id] = {"latency_ms": round(1000 * sum(lat) / max(len(lat), 1), 1), "fps": round(len(lat) / max(sum(lat), 1e-9), 2),
                        "params_M": round(det.n_params() / 1e6, 2),
                        "device": torch.cuda.get_device_name(0) if DEVICE.startswith("cuda") else "cpu", "imgsz": getattr(det, "imgsz", None)}
    timing_file.write_text(json.dumps(timing, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"[évaluation] {model_id:28s} {len(todo)} domaine(s) en {time.time() - t0:.0f} s — {timing[model_id]['latency_ms']} ms/image", flush=True)
    del det
print("DONE evaluate")
