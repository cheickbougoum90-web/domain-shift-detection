"""Chemins, périphérique et constantes. Fonctionne à l'identique sur PC, Google Colab et Kaggle.

Variables d'environnement (toutes facultatives) :
    DSHIFT_DATA   dossier des jeux de données          (défaut : <projet>/data)
    DSHIFT_OUT    dossier des sorties (résultats, poids affinés, jeux d'entraînement préparés)
                  (défaut : <projet>/outputs ; sur Kaggle : /kaggle/working/outputs)
    DSHIFT_DEVICE cpu | cuda | cuda:0                   (défaut : GPU s'il existe)
    DSHIFT_IMGSZ  taille d'entrée des modèles Ultralytics à l'évaluation (défaut : 640)
    CITYSCAPES_DIR, FOGGY_CITYSCAPES_DIR, BDD100K_DIR, KITTI_DIR : emplacement d'un jeu de données
                  s'il n'est pas sous DSHIFT_DATA (cas typique : /kaggle/input/<nom-du-dataset>).
"""
from __future__ import annotations

import os
import random
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
ON_KAGGLE = Path("/kaggle/working").exists()
ON_COLAB = Path("/content").exists() and not ON_KAGGLE


def _dir(env: str, default) -> Path:
    """Chemin issu d'une variable d'environnement ; un chemin relatif est compris par rapport à la racine du projet."""
    p = Path(os.environ.get(env, default))
    return p if p.is_absolute() else (ROOT / p).resolve()


DATA = _dir("DSHIFT_DATA", ROOT / "data")
OUT = _dir("DSHIFT_OUT", "/kaggle/working/outputs" if ON_KAGGLE else ROOT / "outputs")
# Sur Kaggle, poids et code tiers vont dans /kaggle/working (ROOT y est aussi), indépendamment de DSHIFT_OUT :
# changer de dossier de sorties (test éclair, mesure, campagne) ne doit pas obliger à les retélécharger.
_KW = Path("/kaggle/working")
WEIGHTS = _dir("DSHIFT_WEIGHTS", (_KW if ON_KAGGLE else ROOT) / "weights")  # poids pré-entraînés COCO
THIRD_PARTY = _dir("DSHIFT_THIRD_PARTY", (_KW if ON_KAGGLE else ROOT) / "third_party")
SEED = 0
IMG_SIZE = int(os.environ.get("DSHIFT_IMGSZ", 640))

# Indice 0..79 -> category_id COCO (1..90)
COCO80_TO_91 = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 27, 28, 31, 32,
                33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 46, 47, 48, 49, 50, 51, 52, 53, 54, 55, 56, 57, 58, 59,
                60, 61, 62, 63, 64, 65, 67, 70, 72, 73, 74, 75, 76, 77, 78, 79, 80, 81, 82, 84, 85, 86, 87, 88, 89, 90]
COCO_NAMES = ["person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck", "boat", "traffic light",
              "fire hydrant", "stop sign", "parking meter", "bench", "bird", "cat", "dog", "horse", "sheep", "cow",
              "elephant", "bear", "zebra", "giraffe", "backpack", "umbrella", "handbag", "tie", "suitcase", "frisbee",
              "skis", "snowboard", "sports ball", "kite", "baseball bat", "baseball glove", "skateboard", "surfboard",
              "tennis racket", "bottle", "wine glass", "cup", "fork", "knife", "spoon", "bowl", "banana", "apple",
              "sandwich", "orange", "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "chair", "couch",
              "potted plant", "bed", "dining table", "toilet", "tv", "laptop", "mouse", "remote", "keyboard",
              "cell phone", "microwave", "oven", "toaster", "sink", "refrigerator", "book", "clock", "vase", "scissors",
              "teddy bear", "hair drier", "toothbrush"]
PERSON, BICYCLE, CAR, MOTORCYCLE, BUS, TRAIN, TRUCK, TRAFFIC_LIGHT = 0, 1, 2, 3, 5, 6, 7, 9
CLASS_FR = {PERSON: "personne", BICYCLE: "vélo", CAR: "voiture", MOTORCYCLE: "moto", BUS: "bus", TRAIN: "train",
            TRUCK: "camion", TRAFFIC_LIGHT: "feu"}

# ---- modèles : les neuf détecteurs pré-entraînés COCO (niveau 2) et les architectures entraînables (niveaux 1 et 3)
MODELS = ["yolov8s", "yolov8m", "retinanet_r50", "fasterrcnn_mnv3", "fasterrcnn_r50",
          "detr_r50", "rtdetr_r18", "rtdetr_r50", "rfdetr_base"]
TRAINABLE = ["yolov8s", "yolov8m", "rtdetr_l", "fasterrcnn_r50", "retinanet_r50"]
MODEL_LABEL = {"yolov8s": "YOLOv8-S", "yolov8m": "YOLOv8-M", "retinanet_r50": "RetinaNet-R50",
               "fasterrcnn_mnv3": "Faster R-CNN-MNv3", "fasterrcnn_r50": "Faster R-CNN-R50", "detr_r50": "DETR-R50",
               "rtdetr_r18": "RT-DETR-R18", "rtdetr_r50": "RT-DETR-R50", "rfdetr_base": "RF-DETR-B", "rtdetr_l": "RT-DETR-L"}
GROUP = {"yolov8s": "CNN 1 étape", "yolov8m": "CNN 1 étape", "retinanet_r50": "CNN 1 étape",
         "fasterrcnn_mnv3": "CNN 2 étapes", "fasterrcnn_r50": "CNN 2 étapes",
         "detr_r50": "Transformer", "rtdetr_r18": "Transformer", "rtdetr_r50": "Transformer", "rfdetr_base": "Transformer",
         "rtdetr_l": "Transformer"}
GROUP_ORDER = ["CNN 1 étape", "CNN 2 étapes", "Transformer"]
GROUP_COLOR = {"CNN 1 étape": "#2a78d6", "CNN 2 étapes": "#d9541f", "Transformer": "#1baf7a"}
VARIANT_LABEL = {"coco": "poids COCO (sans entraînement)", "base": "affiné sur la source", "aug": "affiné + augmentation",
                 "meteo": "affiné + météo simulée"}


def label(model_id: str) -> str:
    """'yolov8m__aug' -> 'YOLOv8-M (affiné + augmentation)'."""
    arch, _, variant = model_id.partition("__")
    return MODEL_LABEL.get(arch, arch) + (f" ({VARIANT_LABEL.get(variant, variant)})" if variant else "")


def get_device() -> str:
    forced = os.environ.get("DSHIFT_DEVICE")
    if forced:
        return forced
    try:
        import torch

        return "cuda" if torch.cuda.is_available() else "cpu"
    except ImportError:
        return "cpu"


def set_seed(seed: int = SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
    except ImportError:
        pass


def imread_rgb(path) -> np.ndarray:
    img = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(path)
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def find_dir(env: str, names: list[str], marker: str) -> Path | None:
    """Localise un jeu de données : variable d'environnement, puis DSHIFT_DATA, puis les montages Kaggle et Colab.

    `marker` est un sous-chemin qui doit exister dans le dossier (par exemple 'leftImg8bit')."""
    if os.environ.get(env):
        return Path(os.environ[env])
    roots = [DATA, Path("/kaggle/input"), Path("/content"), Path("/content/drive/MyDrive")]
    for root in roots:
        if not root.exists():
            continue
        for name in names:
            cand = root / name
            if (cand / marker).exists():
                return cand
        try:  # un niveau plus bas (archives Kaggle : /kaggle/input/<dataset>/<dossier>)
            for sub in sorted(p for p in root.iterdir() if p.is_dir()):
                if (sub / marker).exists():
                    return sub
                for name in names:
                    if (sub / name / marker).exists():
                        return sub / name
        except OSError:
            pass
    return None
