"""Vidéo de démonstration, construite étape par étape.

Étape 1 : une même scène de test KITTI, de temps clair à brouillard, pluie et nuit simulés (sévérités 1 à 5),
sans détection. Les perturbations sont exactement celles de l'étude (dshift.corruptions, graine = numéro d'image).

    python scripts/video_demo.py --etape 1 [--scene 005663] [--out outputs/video/etape1.mp4]

Étape 2 : écran partagé YOLOv8-M / RT-DETR-L de la phase A (poids *__base.pt) sur la même séquence, avec les seuils
de confiance gelés de l'étude, les objets trouvés et manqués (IoU 0,5, même classe) et les fausses alarmes.

    python scripts/video_demo.py --etape 2 [--weights-dir <dossier des poids>] [--device cuda]

Étape 3 : arrêt sur image en pluie s5 (même cache de détections que l'étape 2), puis les mAP@50:95 de l'étude.

    python scripts/video_demo.py --etape 3 --scene 006589

Étape 4 : même séquence avec les modèles « météo » (poids *__meteo.pt), puis avant / après en pluie s5 et les
mAP@50:95 de l'étude avant / après.

    python scripts/video_demo.py --etape 4 --scene 006589 --device cuda

Étape 5 : conclusion et générique ; puis assemblage des 5 étapes (ffmpeg) :

    python scripts/video_demo.py --etape 5 --scene 006589
    python scripts/video_demo.py --assembler --scene 006589

Recherche d'une scène représentative (étape 3) : passe les scènes de test les plus chargées sous temps clair,
pluie s3 et s5, nuit s4 et s5, et les classe selon l'écart entre leur rappel et le rappel moyen de l'étude
(1 000 images) ; la plus proche montre la tendance moyenne, pas un cas extrême.

    python scripts/video_demo.py --scan [--n-scan 100] --device cuda

Sorties : outputs/video/scan_classement.csv, scan_top5.png et scan_detections.json (à envoyer).

Les détections sont mises en cache dans outputs/video/detections_<scène>.json : la vidéo peut être refaite (mise en
page, durées) sans relancer les modèles, et le fichier JSON suffit pour la refaire sur une autre machine.

Les images KITTI sont cherchées comme dans le reste du projet (variable KITTI_DIR ou data/kitti).
Encodage H.264 avec ffmpeg s'il est installé (lisible partout, y compris dans PowerPoint), sinon mp4v via OpenCV.
"""
from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import csv  # noqa: E402
import json  # noqa: E402

from dshift.config import OUT  # noqa: E402
from dshift.corruptions import corrupt  # noqa: E402
from dshift.datasets import kitti  # noqa: E402
from dshift.scenarios import SCENARIOS  # noqa: E402

CLASSES = SCENARIOS["kitti_meteo"]["classes"]
SEUILS = {"yolov8m__base": 0.40, "rtdetr_l__base": 0.60, "yolov8m__meteo": 0.40, "rtdetr_l__meteo": 0.60}
NOMS = {"yolov8m": "YOLOv8-M", "rtdetr_l": "RT-DETR-L"}
FAMILLE = {"yolov8m": "CNN", "rtdetr_l": "Transformer"}

W, H, FPS = 1280, 720, 25
NAVY, BLUE, ORANGE, PURPLE, WHITE, GREY = "#0B1E3A", "#2F6FDF", "#E8590C", "#7B5BE0", "#FFFFFF", "#AFC0DA"
EFFETS = [("fog", "Brouillard", "voile clair irrégulier", BLUE),
          ("rain", "Pluie", "traînées, voile et assombrissement", ORANGE),
          ("darkness", "Nuit", "sous-exposition simulée (gain + gamma)", PURPLE)]


def font(size, bold=False):
    noms = (["DejaVuSans-Bold.ttf", "arialbd.ttf", "segoeuib.ttf"] if bold else
            ["DejaVuSans.ttf", "arial.ttf", "segoeui.ttf"])
    for n in noms:
        for d in ["", "/usr/share/fonts/truetype/dejavu/", "C:/Windows/Fonts/"]:
            try:
                return ImageFont.truetype(d + n, size)
            except OSError:
                pass
    return ImageFont.load_default()


F_TITRE, F_SOUS, F_EFFET, F_TXT = font(40, True), font(24), font(30, True), font(22)


def fond():
    return Image.new("RGB", (W, H), NAVY)


def carton(lignes):
    """Écran de texte centré : [(texte, police, couleur), ...]."""
    im = fond()
    d = ImageDraw.Draw(im)
    hs = [d.textbbox((0, 0), t, font=f)[3] + 18 for t, f, _ in lignes]
    y = (H - sum(hs)) // 2
    for (t, f, c), h in zip(lignes, hs):
        w = d.textlength(t, font=f)
        d.text(((W - w) / 2, y), t, font=f, fill=c)
        y += h
    return np.asarray(im)


def scene(img_rgb, titre, effet=None, sev=0, couleur=WHITE, detail=""):
    """Image de la scène au centre, titre en haut, effet et jauge de sévérité en bas."""
    im = fond()
    d = ImageDraw.Draw(im)
    d.text((40, 34), titre, font=F_TITRE, fill=WHITE)
    d.text((40, 90), "Même scène de test KITTI, perturbations de l'étude, aucune détection", font=F_SOUS, fill=GREY)
    h = int(img_rgb.shape[0] * W / img_rgb.shape[1])
    y0 = 150
    im.paste(Image.fromarray(cv2.resize(img_rgb, (W, h), interpolation=cv2.INTER_AREA)), (0, y0))
    yb = y0 + h + 40
    if effet is None:
        d.text((40, yb), "Temps clair", font=F_EFFET, fill=WHITE)
        d.text((40, yb + 46), "le domaine source : celui de l'entraînement", font=F_TXT, fill=GREY)
    else:
        d.text((40, yb), effet, font=F_EFFET, fill=couleur)
        d.text((40, yb + 46), detail, font=F_TXT, fill=GREY)
        x0 = W - 40 - 5 * 70
        d.text((x0, yb), f"Sévérité {sev} / 5", font=F_EFFET, fill=WHITE)
        for k in range(5):
            d.rounded_rectangle([x0 + k * 70, yb + 52, x0 + k * 70 + 60, yb + 68], radius=4,
                                fill=couleur if k < sev else "#22385E")
    return np.asarray(im)


def fondu(a, b, sec):
    n = max(1, int(sec * FPS))
    return [(a * (1 - t) + b * t).astype(np.uint8) for t in np.linspace(0, 1, n)]


def tenir(img, sec):
    return [img] * int(sec * FPS)


def etape1(sample):
    img = cv2.cvtColor(cv2.imread(str(sample["path"])), cv2.COLOR_BGR2RGB)
    titre = "Étape 1 — La météo s'intensifie"
    frames = []
    intro = carton([("Démonstration", F_SOUS, GREY),
                    ("CNN contre Transformer face à la météo simulée", F_TITRE, WHITE),
                    ("Étape 1 — la même scène, de plus en plus dégradée", F_SOUS, GREY)])
    frames += tenir(intro, 2.5)
    clair = scene(img, titre)
    frames += fondu(intro, clair, 0.6) + tenir(clair, 2.0)
    prec = clair
    for nom, label, detail, coul in EFFETS:
        for s in range(1, 6):
            cur = scene(corrupt(img, nom, s, seed=sample["id"]), titre, label, s, coul, detail)
            frames += fondu(prec, cur, 0.45) + tenir(cur, 1.2 if s == 5 else 0.5)
            prec = cur
        frames += fondu(prec, clair, 0.5) + tenir(clair, 0.6)
        prec = clair
    fin = carton([("Les deux modèles n'ont vu que du temps clair à l'entraînement.", F_SOUS, GREY),
                  ("Étape 2 : que détectent-ils", F_TITRE, WHITE),
                  ("quand la météo se dégrade ?", F_TITRE, WHITE)])
    frames += fondu(clair, fin, 0.6) + tenir(fin, 2.5)
    return frames


# ------------------------------------------------------------------------------------------------ étapes 2 et 4
def seuils_geles():
    thr = dict(SEUILS)
    for sc in ("kitti_meteo", "kitti_meteo_severites"):
        f = OUT / "results" / sc / "tables" / "resultats.csv"
        if f.exists():
            for r in csv.DictReader(f.open(encoding="utf-8")):
                if r.get("domaine") == "source" and r.get("model") in thr:
                    thr[r["model"]] = float(r["seuil_confiance"])
    return thr


def conditions():
    yield "clean", 0
    for nom, *_ in EFFETS:
        for s in range(1, 6):
            yield nom, s


def detections(sample, keys, weights_dir: Path, device, cache: Path):
    """{clé|effet|sévérité: [[x1, y1, x2, y2, score, classe], ...]} ; calcule seulement ce qui manque au cache."""
    data = json.loads(cache.read_text()) if cache.exists() else {}
    img = cv2.cvtColor(cv2.imread(str(sample["path"])), cv2.COLOR_BGR2RGB)
    for key in keys:
        todo = [(n, s) for n, s in conditions() if f"{key}|{n}|{s}" not in data]
        if not todo:
            continue
        w = weights_dir / f"{key}.pt"
        if not w.exists():
            sys.exit(f"Poids absents : {w} (préciser --weights-dir).")
        if device:
            import os
            os.environ["DSHIFT_DEVICE"] = device
        from dshift.models import load_detector
        det = load_detector(key, str(w), 960)
        print(f"[vidéo] {key} : {len(todo)} conditions")
        for n, s in todo:
            x = img if n == "clean" else corrupt(img, n, s, seed=sample["id"])
            boxes, scores, classes = det.predict(np.ascontiguousarray(x))
            data[f"{key}|{n}|{s}"] = [[*map(float, b), float(sc), int(c)] for b, sc, c in zip(boxes, scores, classes)
                                      if sc >= 0.25 and int(c) in CLASSES]
        cache.parent.mkdir(parents=True, exist_ok=True)
        cache.write_text(json.dumps(data))
        del det
    return data


def iou(a, b):
    x1, y1, x2, y2 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def apparier(dets, gts):
    """Glouton à IoU 0,5, même classe (comme la démo). Renvoie (détections vraies, fausses alarmes, objets manqués)."""
    used, bons, faux = set(), [], []
    for d in sorted(dets, key=lambda d: -d[4]):
        best, j = 0.5, None
        for k, (g, c, ign) in enumerate(gts):
            if k not in used and c == d[5]:
                v = iou(d[:4], g)
                if v >= best:
                    best, j = v, k
        if j is None:
            faux.append(d)
        else:
            used.add(j)
            if not gts[j][2]:
                bons.append(d)
    manques = [g for k, (g, c, ign) in enumerate(gts) if not ign and k not in used]
    return bons, faux, manques


def pointilles(im, box, color, t=1, pas=8):
    x1, y1, x2, y2 = (int(round(v)) for v in box)
    for a, b in [((x1, y1), (x2, y1)), ((x2, y1), (x2, y2)), ((x2, y2), (x1, y2)), ((x1, y2), (x1, y1))]:
        n = max(1, int(np.hypot(b[0] - a[0], b[1] - a[1]) // pas))
        for i in range(0, n, 2):
            p = (int(a[0] + (b[0] - a[0]) * i / n), int(a[1] + (b[1] - a[1]) * i / n))
            q = (int(a[0] + (b[0] - a[0]) * min(i + 1, n) / n), int(a[1] + (b[1] - a[1]) * min(i + 1, n) / n))
            cv2.line(im, p, q, color, t, cv2.LINE_AA)


def hexrgb(h):
    return tuple(int(h[i:i + 2], 16) for i in (1, 3, 5))


def vue_modele(img_rgb, dets, gts, couleur, largeur):
    """Image réduite avec détections (pleines, couleur du modèle), fausses alarmes (jaune) et objets manqués (pointillés)."""
    k = largeur / img_rgb.shape[1]
    im = cv2.resize(img_rgb, (largeur, int(img_rgb.shape[0] * k)), interpolation=cv2.INTER_AREA)
    bons, faux, manques = apparier(dets, gts)
    for g in manques:
        pointilles(im, [v * k for v in g], (255, 255, 255), 1)
    for d, c in [(d, hexrgb(couleur)) for d in bons] + [(d, (255, 210, 0)) for d in faux]:
        x1, y1, x2, y2 = (int(round(v * k)) for v in d[:4])
        cv2.rectangle(im, (x1, y1), (x2, y2), c, 2, cv2.LINE_AA)
    return im, len(bons), len(bons) + len(manques), len(faux)


def ecran_comparaison(img_rgb, cond, rangs, titre, gts, note=None):
    """rangs : [(libellé, sous-libellé, couleur, détections)], deux modèles l'un au-dessus de l'autre."""
    nom, sev = cond
    im = fond()
    d = ImageDraw.Draw(im)
    d.text((24, 18), titre, font=F_EFFET, fill=WHITE)
    lab = dict((e[0], (e[1], e[3])) for e in EFFETS)
    if nom == "clean":
        d.text((W - 24 - d.textlength("Temps clair", font=F_EFFET), 18), "Temps clair", font=F_EFFET, fill=WHITE)
    else:
        txt, coul = lab[nom]
        x0 = W - 24 - 5 * 34
        d.text((x0 - 24 - d.textlength(f"{txt} {sev}/5", font=F_EFFET), 18), f"{txt} {sev}/5", font=F_EFFET, fill=coul)
        for k in range(5):
            d.rounded_rectangle([x0 + k * 34, 32, x0 + k * 34 + 28, 44], radius=3, fill=coul if k < sev else "#22385E")
    larg = 1000
    for r, (libelle, sous, couleur, dets) in enumerate(rangs):
        vue, ok, total, fa = vue_modele(img_rgb, dets, gts, couleur, larg)
        y = 78 + r * (vue.shape[0] + 14)
        im.paste(Image.fromarray(vue), (16, y))
        x = 16 + larg + 18
        d.rounded_rectangle([x - 6, y, W - 12, y + vue.shape[0]], radius=8, fill="#12294D")
        d.text((x + 6, y + 12), libelle, font=F_EFFET, fill=couleur)
        for i, ligne in enumerate(sous.split("\n")):
            d.text((x + 6, y + 52 + i * 24), ligne, font=font(18), fill=GREY)
        d.text((x + 6, y + 110), "Objets trouvés", font=F_TXT, fill=GREY)
        d.text((x + 6, y + 138), f"{ok} / {total}", font=font(44, True), fill=WHITE)
        d.rounded_rectangle([x + 6, y + 200, x + 216, y + 212], radius=4, fill="#22385E")
        if total:
            d.rounded_rectangle([x + 6, y + 200, x + 6 + int(210 * ok / total), y + 212], radius=4, fill=couleur)
        d.text((x + 6, y + 236), f"Fausses alarmes : {fa}", font=F_TXT, fill=GREY)
    d.text((16, H - 20), note or "boîte pleine : objet trouvé · jaune : fausse alarme · pointillés blancs : objet manqué",
           font=font(14), fill=GREY)
    return np.asarray(im)


def sequence_comparaison(sample, keys, data, titre, sous):
    img = cv2.cvtColor(cv2.imread(str(sample["path"])), cv2.COLOR_BGR2RGB)
    thr = seuils_geles()
    gts = [((x, y, x + w, y + h), c, ign) for (x, y, w, h), c, ign in zip(sample["boxes"], sample["classes"], sample["ignore"])
           if c in CLASSES]
    coul = {"yolov8m": BLUE, "rtdetr_l": ORANGE}

    def ecran(n, s):
        x = img if n == "clean" else corrupt(img, n, s, seed=sample["id"])
        rangs = []
        for key in keys:
            arch = key.split("__")[0]
            dets = [dd for dd in data[f"{key}|{n}|{s}"] if dd[4] >= thr[key]]
            rangs.append((NOMS[arch], f"{FAMILLE[arch]} · seuil {thr[key]:.2f}".replace(".", ",") + f"\n{sous[key]}",
                          coul[arch], dets))
        return ecran_comparaison(x, (n, s), rangs, titre, gts)

    frames, clair = [], ecran("clean", 0)
    frames += tenir(clair, 2.0)
    prec = clair
    for nom, *_ in EFFETS:
        for s in range(1, 6):
            cur = ecran(nom, s)
            frames += fondu(prec, cur, 0.3) + tenir(cur, 1.8 if s == 5 else 1.0)
            prec = cur
        frames += fondu(prec, clair, 0.4) + tenir(clair, 0.6)
        prec = clair
    return frames, clair


def etape2(sample, weights_dir, device, cache):
    keys = ["yolov8m__base", "rtdetr_l__base"]
    data = detections(sample, keys, weights_dir, device, cache)
    intro = carton([("Étape 2 — Phase A", F_SOUS, GREY),
                    ("YOLOv8-M (CNN) contre RT-DETR-L (Transformer)", F_TITRE, WHITE),
                    ("affinés sur KITTI par temps clair, seuils de confiance gelés", F_SOUS, GREY)])
    seq, clair = sequence_comparaison(sample, keys, data, "Étape 2 — CNN contre Transformer (phase A)",
                                      {k: "affiné temps clair" for k in keys})
    fin = carton([("Étape 3 : le moment clé", F_TITRE, WHITE), ("pluie, sévérité 5", F_SOUS, GREY)])
    return tenir(intro, 2.5) + fondu(intro, clair, 0.5) + seq + fondu(seq[-1], fin, 0.5) + tenir(fin, 2.0)


# ------------------------------------------------------------------------------------------------ recherche de scène
SCAN_CONDS = [("clean", 0), ("rain", 3), ("rain", 5), ("darkness", 4), ("darkness", 5)]
SCAN_DOM = {("clean", 0): "source", ("rain", 3): "pluie_s3", ("rain", 5): "pluie_s5",
            ("darkness", 4): "nuit_s4", ("darkness", 5): "nuit_s5"}
# rappel moyen de l'étude sur les 1 000 images (kitti_meteo_severites), relu dans les résultats s'ils sont présents
RAPPEL_ETUDE = {("yolov8m__base", "source"): 0.9045, ("yolov8m__base", "pluie_s3"): 0.3523,
                ("yolov8m__base", "pluie_s5"): 0.006, ("yolov8m__base", "nuit_s4"): 0.661,
                ("yolov8m__base", "nuit_s5"): 0.488, ("rtdetr_l__base", "source"): 0.9095,
                ("rtdetr_l__base", "pluie_s3"): 0.5096, ("rtdetr_l__base", "pluie_s5"): 0.1849,
                ("rtdetr_l__base", "nuit_s4"): 0.7716, ("rtdetr_l__base", "nuit_s5"): 0.6455}


def rappel_etude():
    ref = dict(RAPPEL_ETUDE)
    f = OUT / "results" / "kitti_meteo_severites" / "tables" / "resultats.csv"
    if f.exists():
        for r in csv.DictReader(f.open(encoding="utf-8")):
            if (r["model"], r["domaine"]) in ref:
                ref[(r["model"], r["domaine"])] = float(r["rappel"])
    return ref


def verites(sample):
    return [((x, y, x + w, y + h), c, ign) for (x, y, w, h), c, ign in
            zip(sample["boxes"], sample["classes"], sample["ignore"]) if c in CLASSES]


def scan(samples, n, weights_dir, device, dossier: Path):
    keys = ["yolov8m__base", "rtdetr_l__base"]
    cands = sorted(samples.values(), key=lambda s: (-sum(1 for g in verites(s) if not g[2]), s["id"]))[:n]
    cache = dossier / "scan_detections.json"
    data = json.loads(cache.read_text()) if cache.exists() else {}
    if device:
        import os
        os.environ["DSHIFT_DEVICE"] = device
    from dshift.models import load_detector
    for key in keys:
        todo = [(s, c) for s in cands for c in SCAN_CONDS if f"{s['id']:06d}|{key}|{c[0]}|{c[1]}" not in data]
        if not todo:
            continue
        w = weights_dir / f"{key}.pt"
        if not w.exists():
            sys.exit(f"Poids absents : {w} (préciser --weights-dir).")
        det = load_detector(key, str(w), 960)
        print(f"[scan] {key} : {len(todo)} images à traiter")
        imgs = {}
        for i, (s, (nom, sev)) in enumerate(todo):
            if s["id"] not in imgs:
                imgs = {s["id"]: cv2.cvtColor(cv2.imread(str(s["path"])), cv2.COLOR_BGR2RGB)}
            img = imgs[s["id"]]
            x = img if nom == "clean" else corrupt(img, nom, sev, seed=s["id"])
            boxes, scores, classes = det.predict(np.ascontiguousarray(x))
            data[f"{s['id']:06d}|{key}|{nom}|{sev}"] = [[*map(float, b), float(sc), int(c)] for b, sc, c in
                                                         zip(boxes, scores, classes) if sc >= 0.25 and int(c) in CLASSES]
            if i % 100 == 99:
                print(f"[scan]   {i + 1} / {len(todo)}")
        dossier.mkdir(parents=True, exist_ok=True)
        cache.write_text(json.dumps(data))
        del det
    thr, ref = seuils_geles(), rappel_etude()
    lignes = []
    for s in cands:
        gts, ligne, ecart = verites(s), {"scene": f"{s['id']:06d}"}, []
        ligne["objets"] = sum(1 for g in gts if not g[2])
        for key in keys:
            for c in SCAN_CONDS:
                dets = [d for d in data[f"{s['id']:06d}|{key}|{c[0]}|{c[1]}"] if d[4] >= thr[key]]
                bons, _, manques = apparier(dets, gts)
                r = len(bons) / max(1, len(bons) + len(manques))
                ligne[f"{key.split('__')[0]}_{SCAN_DOM[c]}"] = round(r, 3)
                ecart.append(abs(r - ref[(key, SCAN_DOM[c])]))
        ligne["ecart_moyen"] = round(float(np.mean(ecart)), 4)
        lignes.append(ligne)
    lignes.sort(key=lambda l: l["ecart_moyen"])
    with (dossier / "scan_classement.csv").open("w", newline="", encoding="utf-8") as fh:
        wr = csv.DictWriter(fh, fieldnames=list(lignes[0]))
        wr.writeheader()
        wr.writerows(lignes)
    print("\nRéférence (étude, 1 000 images) :",
          ", ".join(f"{k[0].split('__')[0]} {k[1]} {v:.2f}" for k, v in ref.items()))
    print("Scènes les plus proches de la tendance moyenne :")
    for l in lignes[:5]:
        print(f"  {l['scene']}  ({l['objets']} objets)  écart moyen {l['ecart_moyen']:.3f}  "
              f"pluie s5 : YOLO {l['yolov8m_pluie_s5']:.2f} / RT-DETR {l['rtdetr_l_pluie_s5']:.2f}  "
              f"nuit s5 : {l['yolov8m_nuit_s5']:.2f} / {l['rtdetr_l_nuit_s5']:.2f}")
    # planche : pour les 5 premières, pluie s5 vue par chaque modèle
    rangs = []
    for l in lignes[:5]:
        sm = samples[l["scene"]]
        img = corrupt(cv2.cvtColor(cv2.imread(str(sm["path"])), cv2.COLOR_BGR2RGB), "rain", 5, seed=sm["id"])
        vues = []
        for key, coul in zip(keys, [BLUE, ORANGE]):
            dets = [d for d in data[f"{l['scene']}|{key}|rain|5"] if d[4] >= thr[key]]
            v, ok, tot, _ = vue_modele(img, dets, verites(sm), coul, 620)
            cv2.putText(v, f"{l['scene']} {NOMS[key.split('__')[0]]} pluie s5 : {ok}/{tot}", (8, 24),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2, cv2.LINE_AA)
            vues.append(v)
        rangs.append(np.hstack(vues))
    cv2.imwrite(str(dossier / "scan_top5.png"), cv2.cvtColor(np.vstack(rangs), cv2.COLOR_RGB2BGR))
    print(f"\nécrit {dossier / 'scan_classement.csv'}, scan_top5.png et scan_detections.json")


# ------------------------------------------------------------------------------------------------ étape 3
# mAP@50:95 de l'étude sur les 1 000 images de test (kitti_meteo_severites), relus dans les résultats s'ils sont présents
MAP_ETUDE = {("yolov8m__base", "source"): 0.7207, ("rtdetr_l__base", "source"): 0.6801,
             ("yolov8m__base", "nuit_s5"): 0.3463, ("rtdetr_l__base", "nuit_s5"): 0.4530,
             ("yolov8m__base", "pluie_s5"): 0.0126, ("rtdetr_l__base", "pluie_s5"): 0.1047}


def map_etude():
    ref = dict(MAP_ETUDE)
    f = OUT / "results" / "kitti_meteo_severites" / "tables" / "resultats.csv"
    if f.exists():
        for r in csv.DictReader(f.open(encoding="utf-8")):
            if (r["model"], r["domaine"]) in ref:
                ref[(r["model"], r["domaine"])] = float(r["mAP50_95"])
    return ref


def ecran_chiffres(ref):
    """Barres horizontales : mAP@50:95 des deux modèles sur 1 000 images, temps clair / nuit s5 / pluie s5."""
    im = fond()
    d = ImageDraw.Draw(im)
    d.text((40, 30), "Étape 3 — Sur les 1 000 images de test, pas une seule", font=F_EFFET, fill=WHITE)
    d.text((40, 76), "mAP@50:95 de l'étude (plus haut = meilleur), seuils gelés, aucune adaptation", font=F_TXT, fill=GREY)
    groupes = [("Temps clair", "source", WHITE), ("Nuit, sévérité 5", "nuit_s5", PURPLE), ("Pluie, sévérité 5", "pluie_s5", ORANGE)]
    x0, larg, y = 200, 820, 132
    for lab, dom, coul in groupes:
        d.text((40, y), lab, font=F_EFFET, fill=coul)
        y += 44
        for key, c in [("yolov8m__base", BLUE), ("rtdetr_l__base", ORANGE)]:
            v = ref[(key, dom)]
            d.text((x0 - 10 - d.textlength(NOMS[key.split("__")[0]], font=F_TXT), y + 4), NOMS[key.split("__")[0]],
                   font=F_TXT, fill=GREY)
            d.rounded_rectangle([x0, y + 4, x0 + larg, y + 30], radius=5, fill="#12294D")
            d.rounded_rectangle([x0, y + 4, x0 + max(8, int(larg * v / 0.8)), y + 30], radius=5, fill=c)
            d.text((x0 + max(8, int(larg * v / 0.8)) + 12, y + 2), f"{v:.3f}".replace(".", ","), font=F_EFFET, fill=WHITE)
            y += 42
        y += 22
    d.text((40, H - 86), "Sous forte pluie, le CNN s'effondre (÷ 57) ; le Transformer garde une partie des objets (÷ 6,5).",
           font=F_TXT, fill=WHITE)
    d.text((40, H - 52), "Mais les deux restent très loin du temps clair : aucun n'est fiable dans ces conditions.",
           font=F_TXT, fill=GREY)
    return np.asarray(im)


def etape3(sample, data):
    keys = ["yolov8m__base", "rtdetr_l__base"]
    img = cv2.cvtColor(cv2.imread(str(sample["path"])), cv2.COLOR_BGR2RGB)
    thr, gts = seuils_geles(), verites(sample)
    x = corrupt(img, "rain", 5, seed=sample["id"])
    coul = {"yolov8m": BLUE, "rtdetr_l": ORANGE}
    rangs = []
    for key in keys:
        arch = key.split("__")[0]
        dets = [dd for dd in data[f"{key}|rain|5"] if dd[4] >= thr[key]]
        rangs.append((NOMS[arch], f"{FAMILLE[arch]} · seuil {thr[key]:.2f}".replace(".", ",") + "\naffiné temps clair",
                      coul[arch], dets))
    gel = ecran_comparaison(x, ("rain", 5), rangs, "Étape 3 — Le moment clé", gts,
                            note=f"Exemple représentatif : scène {sample['id']:06d}, choisie parmi 100 car la plus proche "
                                 "de la tendance moyenne de l'étude · pointillés : objet manqué")
    intro = carton([("Étape 3 — Le moment clé", F_TITRE, WHITE), ("pluie, sévérité 5", F_SOUS, GREY)])
    chiffres = ecran_chiffres(map_etude())
    fin = carton([("Étape 4 : et si on entraînait les deux modèles", F_TITRE, WHITE),
                  ("avec la météo simulée ?", F_TITRE, WHITE)])
    return (tenir(intro, 2.0) + fondu(intro, gel, 0.5) + tenir(gel, 6.0) + fondu(gel, chiffres, 0.6)
            + tenir(chiffres, 7.0) + fondu(chiffres, fin, 0.6) + tenir(fin, 2.5))


# ------------------------------------------------------------------------------------------------ étape 4
MAP_ETUDE.update({("yolov8m__meteo", "source"): 0.7074, ("rtdetr_l__meteo", "source"): 0.6798,
                  ("yolov8m__meteo", "nuit_s5"): 0.6198, ("rtdetr_l__meteo", "nuit_s5"): 0.6122,
                  ("yolov8m__meteo", "pluie_s5"): 0.5713, ("rtdetr_l__meteo", "pluie_s5"): 0.5355})
TERNE = {"yolov8m": "#24467F", "rtdetr_l": "#7A3A16"}


def ecran_avant_apres(sample, data, thr):
    """Grille 2 × 2 en pluie s5 : lignes = architectures, colonnes = avant (temps clair seul) / après (météo simulée)."""
    img = corrupt(cv2.cvtColor(cv2.imread(str(sample["path"])), cv2.COLOR_BGR2RGB), "rain", 5, seed=sample["id"])
    gts = verites(sample)
    im = fond()
    d = ImageDraw.Draw(im)
    d.text((24, 18), "Étape 4 — Pluie, sévérité 5 : avant / après", font=F_EFFET, fill=WHITE)
    for c, txt in enumerate(["Avant : affiné par temps clair", "Après : entraîné avec la météo simulée"]):
        d.text((24 + c * 628, 70), txt, font=F_TXT, fill=GREY)
    coul = {"yolov8m": BLUE, "rtdetr_l": ORANGE}
    for r, arch in enumerate(["yolov8m", "rtdetr_l"]):
        for c, var in enumerate(["base", "meteo"]):
            key = f"{arch}__{var}"
            dets = [dd for dd in data[f"{key}|rain|5"] if dd[4] >= thr[key]]
            vue, ok, tot, fa = vue_modele(img, dets, gts, coul[arch], 604)
            x, y = 24 + c * 628, 140 + r * 280
            d.text((x, y - 36), f"{NOMS[arch]} ({FAMILLE[arch]}) : {ok} / {tot} objets", font=F_EFFET if False else F_TXT,
                   fill=coul[arch])
            im.paste(Image.fromarray(vue), (x, y))
    d.text((16, H - 20), f"Même scène {sample['id']:06d}, même pluie, mêmes seuils gelés · pointillés : objet manqué",
           font=font(14), fill=GREY)
    return np.asarray(im)


def ecran_chiffres_meteo(ref):
    im = fond()
    d = ImageDraw.Draw(im)
    d.text((40, 26), "Étape 4 — Sur les 1 000 images de test", font=F_EFFET, fill=WHITE)
    d.text((40, 70), "mAP@50:95 avant (teinte sombre) et après l'entraînement avec la météo simulée (teinte vive)",
           font=F_TXT, fill=GREY)
    x0, larg, y = 300, 740, 122
    for lab, dom, coul in [("Pluie, sévérité 5", "pluie_s5", ORANGE), ("Nuit, sévérité 5", "nuit_s5", PURPLE)]:
        d.text((40, y), lab, font=F_EFFET, fill=coul)
        y += 46
        for arch, vive in [("yolov8m", BLUE), ("rtdetr_l", ORANGE)]:
            for var, c, txt in [("base", TERNE[arch], "avant"), ("meteo", vive, "météo")]:
                v = ref[(f"{arch}__{var}", dom)]
                lab2 = f"{NOMS[arch]} {txt}"
                d.text((x0 - 12 - d.textlength(lab2, font=F_TXT), y), lab2, font=F_TXT, fill=GREY)
                d.rounded_rectangle([x0, y + 2, x0 + larg, y + 26], radius=5, fill="#12294D")
                e = max(8, int(larg * v / 0.8))
                d.rounded_rectangle([x0, y + 2, x0 + e, y + 26], radius=5, fill=c)
                d.text((x0 + e + 12, y - 2), f"{v:.3f}".replace(".", ","), font=F_EFFET, fill=WHITE)
                y += 34
            y += 8
        y += 18
    cy = ref[("yolov8m__meteo", "source")] - ref[("yolov8m__base", "source")]
    cr = ref[("rtdetr_l__meteo", "source")] - ref[("rtdetr_l__base", "source")]
    fmt = lambda v: "0,000" if abs(v) < 0.0005 else f"{v:+.3f}".replace(".", ",").replace("-", "−")  # noqa: E731
    d.text((40, H - 50), f"Coût par temps clair : {fmt(cy)} (YOLOv8-M), {fmt(cr)} (RT-DETR-L), presque rien.",
           font=F_TXT, fill=WHITE)
    return np.asarray(im)


def etape4(sample, weights_dir, device, cache):
    keys = ["yolov8m__meteo", "rtdetr_l__meteo"]
    data = detections(sample, ["yolov8m__base", "rtdetr_l__base"] + keys, weights_dir, device, cache)
    intro = carton([("Étape 4 — Modèles « météo »", F_TITRE, WHITE),
                    ("même recette (COCO, 15 époques), mais une image d'entraînement sur deux", F_SOUS, GREY),
                    ("reçoit du brouillard, de la pluie ou de la nuit simulés", F_SOUS, GREY)])
    seq, clair = sequence_comparaison(sample, keys, data, "Étape 4 — Modèles « météo »",
                                      {k: "entraîné avec météo" for k in keys})
    grille = ecran_avant_apres(sample, data, seuils_geles())
    chiffres = ecran_chiffres_meteo(map_etude())
    fin = carton([("Étape 5 : ce qu'il faut retenir", F_TITRE, WHITE)])
    return (tenir(intro, 3.0) + fondu(intro, clair, 0.5) + seq + fondu(seq[-1], grille, 0.6) + tenir(grille, 6.0)
            + fondu(grille, chiffres, 0.6) + tenir(chiffres, 8.0) + fondu(chiffres, fin, 0.6) + tenir(fin, 1.5))


# ------------------------------------------------------------------------------------------------ étape 5
def etape5():
    ref = map_etude()
    v = lambda k, dm: f"{ref[(k, dm)]:.3f}".replace(".", ",")  # noqa: E731
    im = fond()
    d = ImageDraw.Draw(im)
    d.text((60, 50), "Ce qu'il faut retenir", font=F_TITRE, fill=WHITE)
    points = [
        (BLUE, "1", "Sans préparation, le Transformer résiste mieux",
         f"aux fortes dégradations (pluie s5 : {v('rtdetr_l__base', 'pluie_s5')} contre {v('yolov8m__base', 'pluie_s5')} pour le CNN), "
         "mais aucun des deux n'est fiable."),
        (ORANGE, "2", "Entraîner avec la météo simulée fait remonter les deux modèles",
         f"pluie s5 : {v('yolov8m__meteo', 'pluie_s5')} (CNN) et {v('rtdetr_l__meteo', 'pluie_s5')} (Transformer), "
         "pour un coût quasi nul par temps clair."),
        (PURPLE, "3", "L'écart entre architectures disparaît",
         "pour des conditions anticipées, les données comptent plus que l'architecture."),
    ]
    y = 150
    for coul, num, titre, detail in points:
        d.ellipse([60, y, 112, y + 52], fill=coul)
        d.text((86 - d.textlength(num, font=F_EFFET) / 2, y + 8), num, font=F_EFFET, fill=WHITE)
        d.text((136, y), titre, font=F_EFFET, fill=WHITE)
        d.text((136, y + 44), detail, font=F_TXT, fill=GREY)
        y += 122
    d.text((60, y + 10), "Limites : conditions simulées, une seule graine ; à confirmer sur de vraies images.",
           font=F_TXT, fill=GREY)
    fin = carton([("Merci !", F_TITRE, WHITE),
                  ("BOUGOUM Cheick Abdoul Aziz · SISSAO Grace Magdala Wendyam", F_SOUS, GREY),
                  ("Encadrant : Dr KEITA · ESMT — Deep Learning 2026-2027", F_SOUS, GREY)])
    intro = carton([("Étape 5 : ce qu'il faut retenir", F_TITRE, WHITE)])
    res = np.asarray(im)
    return tenir(intro, 1.0) + fondu(intro, res, 0.6) + tenir(res, 10.0) + fondu(res, fin, 0.8) + tenir(fin, 3.0)


def assembler(dossier: Path, scene: str, out: Path):
    """Concatène les 5 étapes (mêmes réglages d'encodage) en une seule vidéo, sans ré-encodage."""
    parts = [dossier / f"etape{e}_{scene}.mp4" for e in range(1, 6)]
    manquants = [p.name for p in parts if not p.exists()]
    if manquants:
        sys.exit("Étapes manquantes : " + ", ".join(manquants))
    if not shutil.which("ffmpeg"):
        sys.exit("ffmpeg est nécessaire pour l'assemblage.")
    liste = dossier / "_liste.txt"
    liste.write_text("".join(f"file '{p.resolve().as_posix()}'\n" for p in parts), encoding="utf-8")
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-f", "concat", "-safe", "0", "-i", str(liste), "-c", "copy",
                    "-movflags", "+faststart", str(out)], check=True)
    liste.unlink()
    print(f"écrit {out}")


def ecrire(frames, out: Path):
    out.parent.mkdir(parents=True, exist_ok=True)
    if shutil.which("ffmpeg"):
        cmd = ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}",
               "-r", str(FPS), "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20",
               "-movflags", "+faststart", str(out)]
        p = subprocess.Popen(cmd, stdin=subprocess.PIPE)
        for f in frames:
            p.stdin.write(f.tobytes())
        p.stdin.close()
        if p.wait() != 0:
            raise RuntimeError("ffmpeg a échoué")
    else:
        vw = cv2.VideoWriter(str(out), cv2.VideoWriter_fourcc(*"mp4v"), FPS, (W, H))
        for f in frames:
            vw.write(cv2.cvtColor(f, cv2.COLOR_RGB2BGR))
        vw.release()
    print(f"écrit {out} — {len(frames) / FPS:.1f} s")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--etape", type=int, default=1, choices=[1, 2, 3, 4, 5])
    ap.add_argument("--weights-dir", type=Path, default=OUT / "finetuned" / "kitti_meteo")
    ap.add_argument("--device", default=None, help="cpu ou cuda (défaut : GPU s'il existe)")
    ap.add_argument("--scene", default="005663", help="numéro de l'image de test KITTI (partition val)")
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--assembler", action="store_true", help="concaténer les étapes 1 à 5 en une seule vidéo")
    ap.add_argument("--scan", action="store_true", help="chercher une scène représentative de la tendance moyenne")
    ap.add_argument("--n-scan", type=int, default=100)
    a = ap.parse_args()
    samples = {f"{s['id']:06d}": s for s in kitti("val", 1000)}
    if a.assembler:
        d = (a.out.parent if a.out else ROOT / "outputs" / "video")
        assembler(d, a.scene, a.out or d / f"demo_complete_{a.scene}.mp4")
        return
    if a.scan:
        scan(samples, a.n_scan, a.weights_dir, a.device, ROOT / "outputs" / "video")
        return
    if a.scene not in samples:
        sys.exit(f"Scène {a.scene} absente des 1 000 images de test.")
    out = a.out or ROOT / "outputs" / "video" / f"etape{a.etape}_{a.scene}.mp4"
    sample = samples[a.scene]
    if a.etape == 1:
        frames = etape1(sample)
    elif a.etape == 2:
        frames = etape2(sample, a.weights_dir, a.device, out.parent / f"detections_{a.scene}.json")
    elif a.etape == 5:
        frames = etape5()
    elif a.etape == 4:
        frames = etape4(sample, a.weights_dir, a.device, out.parent / f"detections_{a.scene}.json")
    else:
        frames = etape3(sample, detections(sample, ["yolov8m__base", "rtdetr_l__base"], a.weights_dir, a.device,
                                           out.parent / f"detections_{a.scene}.json"))
    ecrire(frames, out)


if __name__ == "__main__":
    main()
