"""Jeux de données. Chaque chargeur renvoie une liste d'échantillons homogènes :

    {"id": int, "path": Path, "w": int, "h": int, "boxes": [[x, y, w, h], ...], "classes": [indice COCO-80, ...],
     "ignore": [bool, ...], "op": None | (corruption, sévérité)}

Toutes les classes sont exprimées dans l'espace des 80 classes COCO : un modèle pré-entraîné sur COCO peut donc être
évalué sans adaptation, et un modèle affiné conserve la même tête de classification.
`op` décrit une perturbation appliquée à la lecture (domaines cibles synthétiques du scénario de secours).
"""
from __future__ import annotations

import json
import random
from pathlib import Path

from .config import (BICYCLE, BUS, CAR, COCO80_TO_91, MOTORCYCLE, PERSON, SEED, TRAFFIC_LIGHT, TRAIN, TRUCK, find_dir,
                     imread_rgb)
from .corruptions import corrupt

HELP = {
    "kitti": "KITTI absent : lancer `python scripts/setup_data.py --only kitti` (téléchargement automatique).",
    "cityscapes": "Cityscapes absent : télécharger leftImg8bit_trainvaltest.zip et gtFine_trainvaltest.zip sur "
                  "cityscapes-dataset.com et les décompresser dans data/cityscapes/ (ou définir CITYSCAPES_DIR).",
    "foggy": "Foggy Cityscapes absent : télécharger leftImg8bit_trainvaltest_foggy.zip sur cityscapes-dataset.com et le "
             "décompresser dans data/cityscapes/ (ou définir FOGGY_CITYSCAPES_DIR).",
    "bdd100k": "BDD100K absent : placer images (100k/train, 100k/val) et annotations de détection dans data/bdd100k/ "
               "(ou définir BDD100K_DIR ; sur Kaggle, ajouter un dataset BDD100K au notebook).",
}


class DatasetMissing(FileNotFoundError):
    pass


def _subset(items: list, n: int | None, seed: int = SEED) -> list:
    if n is None or n >= len(items):
        return items
    return sorted(random.Random(seed).sample(items, n))


def _size(path: Path) -> tuple[int, int]:
    from PIL import Image

    with Image.open(path) as im:
        return im.size


# ------------------------------------------------------------------------------------------------ KITTI
def kitti(split: str, n: int | None = None, op=None) -> list[dict]:
    """KITTI 2D (archive Ultralytics, étiquettes YOLO). car, van -> car ; truck ; pedestrian, person_sitting -> person ;
    tram -> train. Cyclistes et « misc » : régions ignorées."""
    root = find_dir("KITTI_DIR", ["kitti"], "images/train")
    if root is None:
        raise DatasetMissing(HELP["kitti"])
    files = _subset(sorted((root / "images" / split).glob("*.png")), n)
    direct = {0: CAR, 1: CAR, 2: TRUCK, 3: PERSON, 4: PERSON, 6: TRAIN}
    ignore = {5: [PERSON, BICYCLE], 7: [CAR, TRUCK]}
    out = []
    for f in files:
        w, h = _size(f)
        s = {"id": int(f.stem), "path": f, "w": w, "h": h, "boxes": [], "classes": [], "ignore": [], "op": op}
        lab = root / "labels" / split / (f.stem + ".txt")
        for line in lab.read_text().splitlines() if lab.exists() else []:
            c, cx, cy, bw, bh = line.split()[:5]
            box = [(float(cx) - float(bw) / 2) * w, (float(cy) - float(bh) / 2) * h, float(bw) * w, float(bh) * h]
            for cls, ign in ([(direct[int(c)], False)] if int(c) in direct else [(t, True) for t in ignore.get(int(c), [])]):
                s["boxes"].append(box)
                s["classes"].append(cls)
                s["ignore"].append(ign)
        out.append(s)
    return out


# ------------------------------------------------------------------------------------------------ Cityscapes
_CITY = {"person": PERSON, "rider": PERSON, "car": CAR, "truck": TRUCK, "bus": BUS, "train": TRAIN,
         "motorcycle": MOTORCYCLE, "bicycle": BICYCLE}


def cityscapes(split: str, n: int | None = None, fog: float | None = None, op=None) -> list[dict]:
    """Cityscapes (annotations fines). Boîtes = rectangle englobant de chaque polygone d'instance.

    person, rider -> person (convention COCO : un cycliste est une personne) ; car ; truck ; bus ; train ; motorcycle ;
    bicycle. Les étiquettes « ...group » (amas d'instances non séparées) deviennent des régions ignorées.
    `fog` (0.005, 0.01 ou 0.02) lit l'image correspondante de Foggy Cityscapes, avec les mêmes annotations."""
    root = find_dir("CITYSCAPES_DIR", ["cityscapes", "Cityscapes"], "gtFine")
    if root is None or not (root / "leftImg8bit").exists():
        raise DatasetMissing(HELP["cityscapes"])
    fog_root = None
    if fog is not None:
        fog_root = find_dir("FOGGY_CITYSCAPES_DIR", ["cityscapes", "foggy_cityscapes", "Cityscapes"], "leftImg8bit_foggy")
        if fog_root is None:
            raise DatasetMissing(HELP["foggy"])
    ann = _subset(sorted((root / "gtFine" / split).glob("*/*_gtFine_polygons.json")), n)
    out = []
    for k, a in enumerate(ann, 1):
        stem = a.name.replace("_gtFine_polygons.json", "")
        city = a.parent.name
        if fog is None:
            path = root / "leftImg8bit" / split / city / f"{stem}_leftImg8bit.png"
        else:
            path = fog_root / "leftImg8bit_foggy" / split / city / f"{stem}_leftImg8bit_foggy_beta_{fog:g}.png"
        if not path.exists():
            continue
        d = json.loads(a.read_text(encoding="utf-8"))
        W, H = d["imgWidth"], d["imgHeight"]
        s = {"id": k, "path": path, "w": W, "h": H, "boxes": [], "classes": [], "ignore": [], "op": op}
        for o in d["objects"]:
            name, group = o["label"], False
            if name.endswith("group"):
                name, group = name[:-5], True
            if name not in _CITY or len(o["polygon"]) < 3:
                continue
            xs = [min(max(p[0], 0), W) for p in o["polygon"]]
            ys = [min(max(p[1], 0), H) for p in o["polygon"]]
            bw, bh = max(xs) - min(xs), max(ys) - min(ys)
            if bw < 4 or bh < 4:
                continue
            s["boxes"].append([float(min(xs)), float(min(ys)), float(bw), float(bh)])
            s["classes"].append(_CITY[name])
            s["ignore"].append(group)
        out.append(s)
    return out


# ------------------------------------------------------------------------------------------------ BDD100K
_BDD = {"pedestrian": PERSON, "person": PERSON, "rider": PERSON, "car": CAR, "truck": TRUCK, "bus": BUS, "train": TRAIN,
        "motorcycle": MOTORCYCLE, "motor": MOTORCYCLE, "bicycle": BICYCLE, "bike": BICYCLE, "traffic light": TRAFFIC_LIGHT}
_bdd_cache: dict = {}


def _bdd_index(root: Path, split: str) -> list[dict]:
    """Index compact des annotations BDD100K d'une partition : [{name, timeofday, weather, boxes, classes}].

    Le fichier d'annotations d'entraînement pèse plus d'un gigaoctet : il est lu une seule fois, en flux si le
    module `ijson` est installé, puis l'index (quelques dizaines de Mo) est mis en cache dans les sorties."""
    from .config import OUT

    cache = OUT / "cache" / f"bdd100k_{split}_index.json"
    if cache.exists():
        return json.loads(cache.read_text(encoding="utf-8"))
    cands = sorted((p for p in root.rglob("*.json") if split in p.name.lower() and "seg" not in p.name.lower()
                    and "index" not in p.name.lower()), key=lambda p: ("det" not in p.name.lower() and "labels" not in p.name.lower(), len(p.name)))
    if not cands:
        raise DatasetMissing(HELP["bdd100k"])
    print(f"[bdd100k] lecture de {cands[0]} (une seule fois)…", flush=True)
    try:
        import ijson

        with cands[0].open("rb") as f:
            frames = list(_bdd_compact(ijson.items(f, "item")))
    except ImportError:
        frames = list(_bdd_compact(json.loads(cands[0].read_text(encoding="utf-8"))))
    cache.parent.mkdir(parents=True, exist_ok=True)
    cache.write_text(json.dumps(frames), encoding="utf-8")
    return frames


def _bdd_compact(frames):
    for f in frames:
        boxes, classes = [], []
        for lab in f.get("labels") or []:
            b = lab.get("box2d")
            if not b or lab.get("category") not in _BDD:
                continue
            bw, bh = float(b["x2"]) - float(b["x1"]), float(b["y2"]) - float(b["y1"])
            if bw < 2 or bh < 2:
                continue
            boxes.append([round(float(b["x1"]), 1), round(float(b["y1"]), 1), round(bw, 1), round(bh, 1)])
            classes.append(_BDD[lab["category"]])
        att = f.get("attributes") or {}
        yield {"name": f["name"], "timeofday": att.get("timeofday"), "weather": att.get("weather"), "boxes": boxes, "classes": classes}


def bdd100k(split: str, n: int | None = None, timeofday: str | None = None, weather: str | None = None, op=None) -> list[dict]:
    """BDD100K, annotations de détection (format officiel `det_20` ou ancien format `bdd100k_labels_images_*`).
    Le filtre (timeofday, weather) sélectionne une condition réelle : ("daytime", "clear"), ("night", "clear")…"""
    root = find_dir("BDD100K_DIR", ["bdd100k", "bdd100k-dataset", "solesensei_bdd100k"], ".")
    if root is None or not root.exists():
        raise DatasetMissing(HELP["bdd100k"])
    if ("frames", split) not in _bdd_cache:
        _bdd_cache[("frames", split)] = _bdd_index(root, split)
        _bdd_cache[("images", split)] = {p.name: p for p in root.rglob("*.jpg") if split in p.parts}
        if not _bdd_cache[("images", split)]:
            raise DatasetMissing(f"BDD100K : aucune image .jpg trouvée dans un dossier « {split} » sous {root}.")
    frames, images = _bdd_cache[("frames", split)], _bdd_cache[("images", split)]
    sel = sorted(f["name"] for f in frames if f["name"] in images
                 and (timeofday is None or f["timeofday"] == timeofday) and (weather is None or f["weather"] == weather))
    if not sel:
        raise DatasetMissing(f"BDD100K : aucune image « {timeofday} / {weather} » dans la partition {split}.")
    by_name = {f["name"]: f for f in frames}
    out = []
    for k, name in enumerate(_subset(sel, n), 1):
        f = by_name[name]
        out.append({"id": k, "path": images[name], "w": 1280, "h": 720, "boxes": f["boxes"], "classes": f["classes"],
                    "ignore": [False] * len(f["boxes"]), "op": op})
    return out


LOADERS = {"kitti": kitti, "cityscapes": cityscapes, "bdd100k": bdd100k}


# ------------------------------------------------------------------------------------------------ utilitaires
def read_image(sample: dict):
    """Image RGB uint8 de l'échantillon, perturbation synthétique éventuelle appliquée (graine = identifiant)."""
    img = imread_rgb(sample["path"])
    if sample.get("op"):
        img = corrupt(img, sample["op"][0], sample["op"][1], seed=sample["id"])
    return img


def to_coco(samples: list[dict], classes: list[int]) -> tuple[dict, list[int]]:
    """Vérité terrain au format COCO restreinte aux `classes` (indices COCO-80) du scénario."""
    keep = set(classes)
    images, anns = [], []
    for s in samples:
        images.append({"id": s["id"], "file_name": Path(s["path"]).name, "width": s["w"], "height": s["h"]})
        for box, c, ign in zip(s["boxes"], s["classes"], s["ignore"]):
            if c in keep:
                anns.append({"id": len(anns) + 1, "image_id": s["id"], "category_id": COCO80_TO_91[c], "bbox": box,
                             "area": box[2] * box[3], "iscrowd": int(ign)})
    cats = [{"id": COCO80_TO_91[c], "name": str(c)} for c in classes]
    return {"images": images, "annotations": anns, "categories": cats}, [COCO80_TO_91[c] for c in classes]
