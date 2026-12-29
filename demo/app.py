"""Démonstration interactive : YOLOv8-M et RT-DETR-L affinés, côte à côte, sous une perturbation choisie.

    python demo/app.py                       # ouvre http://127.0.0.1:7860 dans le navigateur
    python demo/app.py --share               # lien public temporaire (Kaggle, Colab ou autre machine)
    python demo/app.py --weights-dir <dossier contenant yolov8m__base.pt, rtdetr_l__base.pt, *__meteo.pt>

Les poids sont cherchés dans <sorties>/finetuned/kitti_meteo/ (modèles de l'étude *__base.pt et modèles
« météo » *__meteo.pt), ou dans --weights-dir. Cinq comparaisons sont proposées : étude principale (CNN ↔ Transformer),
modèles « météo », chaque architecture avant et après l'entraînement « météo », et modèles COCO d'origine.

Ce que montre l'interface, pour une image de test KITTI (avec sa vérité terrain) ou une image importée :
l'image perturbée (brouillard, pluie, nuit… sévérité 1 à 5), les détections de chaque modèle, le temps d'inférence,
et, quand la vérité terrain est connue, les objets trouvés, manqués et les fausses alarmes à IoU 0,5.
"""
from __future__ import annotations

import argparse
import csv
import random
from concurrent.futures import ThreadPoolExecutor
import sys
import faulthandler
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import cv2  # noqa: E402
import numpy as np  # noqa: E402

from dshift.config import CLASS_FR, COCO_NAMES, OUT, get_device, imread_rgb  # noqa: E402
from dshift.corruptions import corrupt  # noqa: E402
from dshift.scenarios import SCENARIOS  # noqa: E402

SCENARIO = "kitti_meteo"
CLASSES = SCENARIOS[SCENARIO]["classes"]
PERTURBATIONS = {  # libellé -> nom de la fonction de perturbation
    "Aucune (temps clair)": "clean",
    "Brouillard": "fog",
    "Pluie": "rain",
    "Nuit (sous-exposition)": "darkness",
    "Sur-exposition": "brightness",
    "Contraste réduit": "contrast",
    "Bruit": "gaussian_noise",
    "Flou": "gaussian_blur",
}
COLORS = {0: (230, 80, 40), 2: (40, 120, 230), 7: (40, 170, 90), 6: (160, 60, 200)}  # RVB par classe COCO
# seuils de confiance gelés de l'étude (meilleur F1 sur la source) ; relus dans les résultats s'ils sont présents
DEFAULT_THR = {"yolov8m__base": 0.40, "rtdetr_l__base": 0.60, "yolov8m__meteo": 0.40, "rtdetr_l__meteo": 0.60,
               "yolov8m": 0.50, "rtdetr_l": 0.60}
ARCH_LABEL = {"yolov8m": "YOLOv8-M (CNN)", "rtdetr_l": "RT-DETR-L (Transformer)"}
VARIANT_LABEL = {"base": "affiné sur KITTI", "meteo": "entraîné avec la météo simulée", "": "poids COCO (non affiné)"}
# jeux de modèles proposés : libellé -> (deux modèles affichés côte à côte, classes de l'étude seulement ?)
MODEL_SETS = {
    "Étude principale : YOLOv8-M ↔ RT-DETR-L (affinés sur KITTI)": (["yolov8m__base", "rtdetr_l__base"], True),
    "Modèles « météo » : YOLOv8-M ↔ RT-DETR-L (robustes)": (["yolov8m__meteo", "rtdetr_l__meteo"], True),
    "YOLOv8-M : affiné ↔ « météo »": (["yolov8m__base", "yolov8m__meteo"], True),
    "RT-DETR-L : affiné ↔ « météo »": (["rtdetr_l__base", "rtdetr_l__meteo"], True),
    "Pré-entraînés COCO (80 classes, images quelconques)": (["yolov8m", "rtdetr_l"], False),
}
SET_NAMES = list(MODEL_SETS)


def model_label(key):
    arch, _, var = key.partition("__")
    return f"{ARCH_LABEL[arch]} · {VARIANT_LABEL[var]}"


def parse():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--weights-dir", default=None)
    ap.add_argument("--share", action="store_true", help="lien public temporaire (gradio)")
    ap.add_argument("--port", type=int, default=7860)
    ap.add_argument("--device", default=None, help="cpu ou cuda (défaut : GPU s'il existe)")
    ap.add_argument("--n-images", type=int, default=60, help="nombre d'images de test KITTI proposées")
    return ap.parse_args()


def frozen_thresholds() -> dict:
    """Seuils gelés lus dans les résultats de l'étude et des améliorations s'ils sont présents."""
    thr = dict(DEFAULT_THR)
    for sc in (SCENARIO, "kitti_meteo_severites"):
        f = OUT / "results" / sc / "tables" / "resultats.csv"
        if f.exists():
            for r in csv.DictReader(f.open(encoding="utf-8")):
                if r["domaine"] == "source" and r["model"] in thr:
                    thr[r["model"]] = float(r["seuil_confiance"])
    return thr


def load_model(key, weights_dir: Path):
    """Charge un modèle ; renvoie (détecteur, libellé) ou (None, message d'erreur) si ses poids sont absents."""
    from dshift.models import load_detector

    if "__" not in key:
        return load_detector(key), model_label(key)
    w = weights_dir / f"{key}.pt"
    if not w.exists():
        return None, f"poids absents : {w}"
    return load_detector(key, str(w), 960), model_label(key)


def test_images(n: int) -> list[dict]:
    try:
        from dshift.datasets import kitti

        samples = kitti("val")
    except Exception as e:  # noqa: BLE001
        print("[démo] images KITTI indisponibles :", e)
        return []
    random.Random(0).shuffle(samples)
    keep = [s for s in samples if any(c in CLASSES for c in s["classes"])]
    return keep[:n]


def iou(a, b):
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def match(dets, gts):
    """Appariement glouton à IoU 0,5, même classe. Renvoie (vrais positifs, fausses alarmes, manqués)."""
    used, tp, fp = set(), 0, 0
    for box, score, cls in sorted(dets, key=lambda d: -d[1]):
        best, j = 0.5, None
        for k, (gbox, gcls, ign) in enumerate(gts):
            if k not in used and gcls == cls:
                v = iou(box, gbox)
                if v >= best:
                    best, j = v, k
        if j is None:
            fp += 1
        elif gts[j][2]:
            used.add(j)  # région ignorée : ni vrai positif ni fausse alarme
        else:
            used.add(j)
            tp += 1
    fn = sum(1 for k, g in enumerate(gts) if not g[2] and k not in used)
    return tp, fp, fn


def draw(img, items, gt=False):
    out = img.copy()
    t = max(1, round(out.shape[1] / 600))
    for box, score, cls in items:
        x1, y1, x2, y2 = (int(round(v)) for v in box)
        color = (255, 255, 255) if gt else COLORS.get(cls, (255, 200, 0))
        cv2.rectangle(out, (x1, y1), (x2, y2), color, t + (0 if gt else 1))
        txt = CLASS_FR.get(cls, COCO_NAMES[cls] if 0 <= cls < len(COCO_NAMES) else str(cls)) + ("" if gt else f" {score:.2f}")
        (tw, th), _ = cv2.getTextSize(txt, cv2.FONT_HERSHEY_SIMPLEX, 0.5 * t, 1)
        cv2.rectangle(out, (x1, max(0, y1 - th - 6)), (x1 + tw + 4, y1), color, -1)
        cv2.putText(out, txt, (x1 + 2, y1 - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.5 * t, (0, 0, 0) if gt else (255, 255, 255), 1,
                    cv2.LINE_AA)
    return out


def main():
    args = parse()
    faulthandler.enable()  # en cas de plantage natif (CUDA sous Windows), affiche où il s'est produit
    if args.device:
        import os

        os.environ["DSHIFT_DEVICE"] = args.device
    import gradio as gr

    print("[démo] périphérique :", get_device())
    # Tous les calculs PyTorch (chargement, préchauffage, inférence) dans UN SEUL fil d'exécution dédié : Gradio
    # appelle les fonctions depuis des fils différents, ce qui fait planter CUDA sous Windows (access violation).
    gpu = ThreadPoolExecutor(max_workers=1, thread_name_prefix="inference")
    wdir = Path(args.weights_dir) if args.weights_dir else OUT / "finetuned" / SCENARIO
    thr_frozen = frozen_thresholds()
    images = test_images(args.n_images)
    names = [f"KITTI test n° {k + 1:02d} — {s['path'].name}" for k, s in enumerate(images)]
    cache = {}

    def get(key):
        """Modèle chargé (une seule fois, dans le fil d'inférence) ou None et un message si ses poids manquent."""
        if key not in cache:
            det, label = gpu.submit(load_model, key, wdir).result()
            if det is not None:
                gpu.submit(det.predict, np.zeros((375, 1242, 3), np.uint8)).result()  # préchauffage
            cache[key] = (det, label)
        return cache[key]

    for key in MODEL_SETS[SET_NAMES[0]][0]:
        det, label = get(key)
        print(f"[démo] {key} : {'prêt' if det is not None else label}")
    present = [n for n, (keys, _) in MODEL_SETS.items() if all("__" not in k or (wdir / f"{k}.pt").exists() for k in keys)]
    print("[démo] jeux de modèles disponibles :", ", ".join(present))

    def get_models(model_set):
        keys, only_study = MODEL_SETS[model_set]
        out = {}
        for key in keys:
            det, label = get(key)
            if det is None:
                raise gr.Error(f"{model_label(key)} : {label}. Décompresser la sauvegarde correspondante dans outputs.")
            out[key] = (det, label)
        return out, thr_frozen, only_study

    def run(choice, upload, pert_label, severity, use_frozen, thr, model_set=SET_NAMES[0]):
        if upload is not None:
            img, gts, seed, src = np.asarray(upload)[..., :3].copy(), None, 0, "image importée (pas de vérité terrain)"
        elif choice:
            s = images[names.index(choice)]
            img, seed, src = imread_rgb(s["path"]), s["id"], choice
            gts = [((x, y, x + w, y + h), c, ign) for (x, y, w, h), c, ign in zip(s["boxes"], s["classes"], s["ignore"])
                   if c in CLASSES]
        else:
            msg = ("Aucune image : choisir une image de test KITTI ou importer une image."
                   + ("" if names else " (Images KITTI introuvables : lancer `python scripts/setup_data.py --only kitti` ou définir KITTI_DIR.)"))
            return None, None, None, msg
        pert = PERTURBATIONS[pert_label]
        img_p = corrupt(img, pert, int(severity), seed=seed) if pert != "clean" else img
        gt_view = draw(img_p, [(b, 1.0, c) for b, c, ign in gts if not ign], gt=True) if gts else img_p
        outs, rows = [], []
        cur_models, cur_thr, only_study = get_models(model_set)
        for arch, (det, label) in cur_models.items():
            t0 = time.perf_counter()
            try:
                boxes, scores, classes = gpu.submit(det.predict, np.array(img_p, dtype=np.uint8, copy=True)).result()
            except Exception as e:  # noqa: BLE001
                raise gr.Error(f"{label} : échec de la détection ({type(e).__name__}: {e})")
            ms = (time.perf_counter() - t0) * 1000
            th = cur_thr.get(arch, 0.5) if use_frozen else thr  # arch = clé du modèle
            dets = [(b, float(s_), int(c)) for b, s_, c in zip(boxes, scores, classes)
                    if s_ >= th and (int(c) in CLASSES or not only_study)]
            outs.append(draw(img_p, dets))
            row = f"| {label} | {th:.2f} | {len(dets)} | {ms:.0f} ms |"
            if gts:
                tp, fp, fn = match(dets, gts)
                n_gt = tp + fn
                row += f" {tp} / {n_gt} | {fn} | {fp} |"
            rows.append(row)
        head = "| Modèle | Seuil | Détections | Temps |" + (" Objets trouvés | Manqués | Fausses alarmes |" if gts else "")
        sep = "|---|---|---|---|" + ("---|---|---|" if gts else "")
        cond = pert_label if pert == "clean" else f"{pert_label}, sévérité {int(severity)}"
        md = f"**Image** : {src}  \n**Condition** : {cond}\n\n" + "\n".join([head, sep, *rows])
        if gts:
            md += "\n\nObjet trouvé : boîte de la bonne classe qui recouvre l'objet réel à au moins 50 % (IoU ≥ 0,5)."
        if not only_study:
            md += ("\n\nModèles COCO (non affinés) : toutes les classes COCO sont affichées"
                   + (" ; le décompte ne compare qu'aux 4 classes annotées dans KITTI." if gts else "."))
        return gt_view, gr.update(value=outs[0], label=list(cur_models.values())[0][1]), \
            gr.update(value=outs[1], label=list(cur_models.values())[1][1]), md

    labels = [model_label(k) for k in MODEL_SETS[SET_NAMES[0]][0]]
    with gr.Blocks(title="Détection et changement de domaine") as app:
        gr.Markdown("## Détecteurs CNN et Transformer face au changement de domaine — démonstration\n"
                    "Modèles affinés sur KITTI par temps clair (et modèles « météo » entraînés avec la météo simulée), "
                    "testés **sans adaptation** sous une condition choisie. "
                    "BOUGOUM Cheick Abdoul Aziz · SISSAO Grace Magdala Wendyam — ESMT, Deep Learning, 2026-2027")
        with gr.Row():
            with gr.Column(scale=1):
                choice = gr.Dropdown(names, value=names[0] if names else None, label="Image de test KITTI")
                rnd = gr.Button("Image au hasard")
                upload = gr.Image(type="numpy", label="…ou importer une image (prioritaire)")
                mset = gr.Radio(SET_NAMES, value=SET_NAMES[0], label="Modèles comparés")
                pert = gr.Radio(list(PERTURBATIONS), value="Brouillard", label="Perturbation")
                sev = gr.Slider(1, 5, value=3, step=1, label="Sévérité")
                use_frozen = gr.Checkbox(True, label="Seuils de confiance de l'étude (gelés sur la source)")
                thr = gr.Slider(0.05, 0.95, value=0.5, step=0.05, label="Seuil commun (si la case est décochée)")
                go = gr.Button("Détecter", variant="primary")
            with gr.Column(scale=3):
                gt_img = gr.Image(label="Image perturbée et vérité terrain (boîtes blanches)")
                table = gr.Markdown()
                a = gr.Image(label=labels[0])
                b = gr.Image(label=labels[1])
        inputs = [choice, upload, pert, sev, use_frozen, thr, mset]
        go.click(run, inputs, [gt_img, a, b, table])
        rnd.click(lambda: random.choice(names) if names else None, None, choice).then(run, inputs, [gt_img, a, b, table])
        for comp in (choice, upload, pert, sev, mset):
            comp.change(run, inputs, [gt_img, a, b, table])
    app.launch(server_name="0.0.0.0" if args.share else "127.0.0.1", server_port=args.port, share=args.share,
               inbrowser=not args.share)


if __name__ == "__main__":
    main()
