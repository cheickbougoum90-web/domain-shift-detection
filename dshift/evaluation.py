"""Évaluation : mAP COCO (pycocotools), précision/rappel/F1 à seuil fixé, typologie d'erreurs."""
from __future__ import annotations

import contextlib
import io
import json
from pathlib import Path

import numpy as np
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

from .config import COCO80_TO_91

_CAT2IDX = {c: i for i, c in enumerate(COCO80_TO_91)}


def save_preds(path: Path, rows: list) -> None:
    """rows : [image_id, x, y, w, h, score, cls80]."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(rows), encoding="utf-8")


def load_preds(path: Path) -> list:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def make_coco(gt: dict) -> COCO:
    coco = COCO()
    coco.dataset = gt
    with contextlib.redirect_stdout(io.StringIO()):
        coco.createIndex()
    return coco


def coco_metrics(coco: COCO, rows: list, cat_ids: list[int], img_ids: list[int] | None = None) -> dict:
    """mAP@[.5:.95], AP50, AP75, AP par taille, AR@100. Seules les classes `cat_ids` sont évaluées."""
    keep = set(cat_ids)
    img_ok = set(img_ids) if img_ids is not None else None
    dets = [{"image_id": r[0], "bbox": r[1:5], "score": r[5], "category_id": COCO80_TO_91[int(r[6])]}
            for r in rows if COCO80_TO_91[int(r[6])] in keep and (img_ok is None or r[0] in img_ok)]
    names = ["mAP", "AP50", "AP75", "APs", "APm", "APl", "AR1", "AR10", "AR100", "ARs", "ARm", "ARl"]
    if not dets:
        return {**{k: 0.0 for k in names}, "per_class": {}, "per_class50": {}}
    with contextlib.redirect_stdout(io.StringIO()):
        ev = COCOeval(coco, coco.loadRes(dets), "bbox")
        ev.params.catIds = sorted(keep)
        ev.params.imgIds = sorted(img_ok) if img_ok is not None else sorted(coco.getImgIds())
        ev.evaluate()
        ev.accumulate()
        ev.summarize()
    out = {k: max(float(v), 0.0) for k, v in zip(names, ev.stats)}
    # AP par classe : précision[T, R, K, A, M] moyennée sur les seuils d'IoU (0,50:0,95) et les rappels, toutes tailles
    prec = ev.eval["precision"][:, :, :, 0, -1]
    per_class, per_class50 = {}, {}
    for k, cat in enumerate(ev.params.catIds):
        v, v50 = prec[:, :, k], prec[0, :, k]
        per_class[_CAT2IDX[cat]] = float(v[v > -1].mean()) if (v > -1).any() else float("nan")
        per_class50[_CAT2IDX[cat]] = float(v50[v50 > -1].mean()) if (v50 > -1).any() else float("nan")
    out["per_class"], out["per_class50"] = per_class, per_class50
    return out


# --------------------------------------------------------------------------------------
# Appariement détections / vérité terrain à IoU 0,5 (pour P/R/F1 et la typologie d'erreurs)
# --------------------------------------------------------------------------------------
def _iou(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """IoU entre boîtes xywh a [N,4] et b [M,4]."""
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)), np.float32)
    ax2, ay2, bx2, by2 = a[:, 0] + a[:, 2], a[:, 1] + a[:, 3], b[:, 0] + b[:, 2], b[:, 1] + b[:, 3]
    iw = np.clip(np.minimum(ax2[:, None], bx2[None]) - np.maximum(a[:, None, 0], b[None, :, 0]), 0, None)
    ih = np.clip(np.minimum(ay2[:, None], by2[None]) - np.maximum(a[:, None, 1], b[None, :, 1]), 0, None)
    inter = iw * ih
    return inter / (a[:, 2:3] * a[:, 3:4] + (b[:, 2] * b[:, 3])[None] - inter + 1e-9)


def _index(gt: dict, rows: list, cat_ids, img_ids=None):
    keep = set(cat_ids)
    ids = [im["id"] for im in gt["images"] if img_ids is None or im["id"] in set(img_ids)]
    g = {i: [] for i in ids}
    for a in gt["annotations"]:
        if a["image_id"] in g and a["category_id"] in keep:
            g[a["image_id"]].append((*a["bbox"], _CAT2IDX[a["category_id"]], a.get("iscrowd", 0), a["id"]))
    d = {i: [] for i in ids}
    for r in rows:
        if r[0] in d and COCO80_TO_91[int(r[6])] in keep:
            d[r[0]].append(r[1:7])
    return ids, g, d


def match_stats(gt: dict, rows: list, cat_ids, conf: float, img_ids=None, iou_thr: float = 0.5) -> dict:
    """Compte TP/FP/FN (micro) et ventile les erreurs à la manière de TIDE (Bolya et al., 2020).

    Types de faux positifs : `cls` (bien localisé, mauvaise classe), `loc` (bonne classe, 0,1 <= IoU < 0,5),
    `dup` (doublon d'un objet déjà détecté), `bkg` (fond : IoU < 0,1 avec tout objet), `both` (reste).
    `miss` : objets de vérité terrain non détectés. Les régions `iscrowd` sont ignorées.
    """
    ids, g, d = _index(gt, rows, cat_ids, img_ids)
    out = dict(tp=0, fp=0, fn=0, cls=0, loc=0, dup=0, bkg=0, both=0, miss=0, n_gt=0, n_det=0)
    hits: set[int] = set()  # identifiants des annotations détectées (analyse de complémentarité)
    for i in ids:
        G = np.array(g[i], np.float64).reshape(-1, 7)
        D = np.array([x for x in d[i] if x[4] >= conf], np.float32).reshape(-1, 6)
        D = D[np.argsort(-D[:, 4])] if len(D) else D  # colonnes : x, y, w, h, score, classe
        real, crowd = G[G[:, 5] == 0], G[G[:, 5] == 1]
        iou = _iou(D[:, :4], real[:, :4])
        iou_c = _iou(D[:, :4], crowd[:, :4])
        used = np.zeros(len(real), bool)
        out["n_gt"] += len(real)
        for k in range(len(D)):
            same = real[:, 4] == D[k, 5]
            cand = np.where(same & ~used & (iou[k] >= iou_thr))[0]
            if len(cand):
                j = cand[np.argmax(iou[k, cand])]
                used[j] = True
                hits.add(int(real[j, 6]))
                out["tp"] += 1
                continue
            if len(crowd) and ((crowd[:, 4] == D[k, 5]) & (iou_c[k] >= 0.3)).any():
                continue  # détection dans une région ignorée
            out["fp"] += 1
            best_same = (iou[k] * same).max() if len(real) else 0.0
            best_other = (iou[k] * ~same).max() if len(real) else 0.0
            if len(real) and (same & used & (iou[k] >= iou_thr)).any():
                out["dup"] += 1
            elif best_other >= iou_thr:
                out["cls"] += 1
            elif best_same >= 0.1:
                out["loc"] += 1
            elif max(best_same, best_other) < 0.1:
                out["bkg"] += 1
            else:
                out["both"] += 1
        out["n_det"] += len(D)
        out["fn"] += int((~used).sum())
    out["miss"] = out["fn"]
    p = out["tp"] / max(out["tp"] + out["fp"], 1)
    r = out["tp"] / max(out["n_gt"], 1)
    out.update(precision=p, recall=r, f1=2 * p * r / max(p + r, 1e-9), hits=hits)
    return out


def best_f1_threshold(gt: dict, rows: list, cat_ids, img_ids=None) -> float:
    """Seuil de confiance maximisant le F1 (IoU 0,5) : fixé sur clean puis gelé sous shift."""
    grid = np.round(np.arange(0.05, 0.96, 0.05), 2)
    f1 = [match_stats(gt, rows, cat_ids, float(c), img_ids)["f1"] for c in grid]
    return float(grid[int(np.argmax(f1))])
