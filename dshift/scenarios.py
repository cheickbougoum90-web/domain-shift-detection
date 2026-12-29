"""Scénarios de changement de domaine. Changer de jeu de données = changer de scénario (`--scenario`).

Un scénario fixe : le domaine source (partitions d'entraînement et de validation), un ou plusieurs domaines cibles,
et la liste des classes évaluées (communes à la source et aux cibles). Les cibles ne servent JAMAIS à l'entraînement
ni au choix des hyperparamètres.
"""
from __future__ import annotations

from .config import BICYCLE, BUS, CAR, MOTORCYCLE, PERSON, TRAFFIC_LIGHT, TRAIN, TRUCK
from .datasets import LOADERS, DatasetMissing

ROAD7 = [PERSON, BICYCLE, CAR, MOTORCYCLE, BUS, TRAIN, TRUCK]

SCENARIOS = {
    # --- scénario principal recommandé par la note de cadrage
    "cityscapes_foggy": {
        "title": "Cityscapes (temps clair) → Foggy Cityscapes (brouillard)",
        "shift": "météo / visibilité",
        "needs": "Cityscapes + Foggy Cityscapes (inscription sur cityscapes-dataset.com)",
        "classes": ROAD7,
        "train": ("cityscapes", {"split": "train"}),
        "source": ("cityscapes", {"split": "val"}),
        "targets": {
            "brouillard_leger": ("Brouillard léger (β = 0,005)", "cityscapes", {"split": "val", "fog": 0.005}),
            "brouillard_moyen": ("Brouillard moyen (β = 0,01)", "cityscapes", {"split": "val", "fog": 0.01}),
            "brouillard_dense": ("Brouillard dense (β = 0,02)", "cityscapes", {"split": "val", "fog": 0.02}),
        },
        "main_target": "brouillard_dense",
    },
    # --- remplacement n° 1 : conditions réelles, même caméra
    "bdd_jour_nuit": {
        "title": "BDD100K jour clair → nuit et pluie",
        "shift": "luminosité et météo réelles",
        "needs": "BDD100K (images 100k + annotations de détection ; disponible sur Kaggle)",
        "classes": ROAD7 + [TRAFFIC_LIGHT],
        "train": ("bdd100k", {"split": "train", "timeofday": "daytime", "weather": "clear"}),
        "source": ("bdd100k", {"split": "val", "timeofday": "daytime", "weather": "clear"}),
        "targets": {
            "nuit": ("Nuit claire", "bdd100k", {"split": "val", "timeofday": "night", "weather": "clear"}),
            "pluie": ("Pluie de jour", "bdd100k", {"split": "val", "timeofday": "daytime", "weather": "rainy"}),
        },
        "main_target": "nuit",
    },
    # --- remplacement n° 2 : changement de caméra et de pays
    "kitti_vers_cityscapes": {
        "title": "KITTI → Cityscapes",
        "shift": "caméra / géographie",
        "needs": "KITTI (téléchargement automatique) + Cityscapes",
        "classes": [PERSON, CAR, TRUCK, TRAIN],
        "train": ("kitti", {"split": "train"}),
        "source": ("kitti", {"split": "val"}),
        "targets": {"cityscapes": ("Cityscapes val", "cityscapes", {"split": "val"})},
        "main_target": "cityscapes",
    },
    # --- scénario de secours : aucune inscription, tout se télécharge seul
    "kitti_meteo": {
        "title": "KITTI (temps clair) → KITTI sous intempéries simulées",
        "shift": "météo / visibilité simulées",
        "needs": "KITTI uniquement (téléchargement automatique, sans inscription)",
        "classes": [PERSON, CAR, TRUCK, TRAIN],
        "train": ("kitti", {"split": "train"}),
        "source": ("kitti", {"split": "val"}),
        "targets": {
            "brouillard_moyen": ("Brouillard simulé, sévérité 3", "kitti", {"split": "val", "op": ("fog", 3)}),
            "brouillard_dense": ("Brouillard simulé, sévérité 5", "kitti", {"split": "val", "op": ("fog", 5)}),
            "pluie": ("Pluie simulée, sévérité 3", "kitti", {"split": "val", "op": ("rain", 3)}),
            "nuit": ("Sous-exposition, sévérité 4", "kitti", {"split": "val", "op": ("darkness", 4)}),
        },
        "main_target": "brouillard_dense",
        # Les cibles sont produites par le code de perturbation lui-même : l'augmentation ne doit pas utiliser les
        # mêmes perturbations, sinon le modèle « augmenté » aurait vu le domaine cible pendant l'entraînement.
        "aug_exclude": ["fog", "darkness", "rain"],
    },
}

# Balayage des 5 sévérités de chaque effet météo, sur les mêmes 1 000 images de test que kitti_meteo. Les modèles
# évalués sont ceux entraînés dans le scénario kitti_meteo (pas de nouvel entraînement pour ce scénario).
_EFFETS = [("brouillard", "Brouillard", "fog"), ("pluie", "Pluie", "rain"), ("nuit", "Nuit", "darkness")]
SCENARIOS["kitti_meteo_severites"] = {
    "title": "KITTI (temps clair) → brouillard, pluie et nuit simulés, sévérités 1 à 5",
    "shift": "météo / visibilité simulées, intensité croissante",
    "needs": "KITTI uniquement (téléchargement automatique, sans inscription)",
    "classes": SCENARIOS["kitti_meteo"]["classes"],
    "train": SCENARIOS["kitti_meteo"]["train"],
    "source": SCENARIOS["kitti_meteo"]["source"],
    "targets": {f"{key}_s{sev}": (f"{lab}, sévérité {sev}", "kitti", {"split": "val", "op": (op, sev)})
                for key, lab, op in _EFFETS for sev in range(1, 6)},
    "main_target": "pluie_s3",
    "weights_from": "kitti_meteo",
}
DEFAULT = "cityscapes_foggy"


def load_split(scenario: str, split: str, n: int | None = None) -> list[dict]:
    """split : 'train', 'source' ou le nom d'une cible."""
    sc = SCENARIOS[scenario]
    if split in ("train", "source"):
        name, kw = sc[split]
    else:
        _, name, kw = sc["targets"][split]
    return LOADERS[name](n=n, **kw)


def available(scenario: str) -> tuple[bool, str]:
    """(utilisable ?, message) : vérifie la présence des données sans les charger en entier."""
    try:
        load_split(scenario, "source", n=1)
        for t in SCENARIOS[scenario]["targets"]:
            load_split(scenario, t, n=1)
        load_split(scenario, "train", n=1)
        return True, "données présentes"
    except DatasetMissing as e:
        return False, str(e)
    except Exception as e:  # noqa: BLE001
        return False, f"{type(e).__name__}: {e}"
