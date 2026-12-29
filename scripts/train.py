"""Affine un détecteur pré-entraîné COCO sur le domaine SOURCE d'un scénario (protocole A de la note de cadrage).

    python scripts/train.py --scenario cityscapes_foggy --arch yolov8m --variant base
    python scripts/train.py --scenario cityscapes_foggy --arch rtdetr_l --variant aug

Deux variantes, à budget strictement identique (mêmes images, mêmes époques, même graine) :
    base : images source propres ;
    aug  : une image sur deux est remplacée par une version perturbée (brouillard, luminosité, sous-exposition,
           contraste, bruit, flou), pour simuler des variations que le domaine cible peut présenter.
Aucune image ni annotation du domaine cible n'est utilisée. Les annotations sont exprimées dans les classes COCO
et la tête de classification d'origine est conservée : le modèle affiné s'évalue comme les autres.
Un entraînement interrompu (session Colab ou Kaggle expirée) reprend là où il s'était arrêté.
"""
import argparse
import json
import random
import shutil
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import cv2
import numpy as np

from dshift.config import COCO80_TO_91, COCO_NAMES, SEED, WEIGHTS, get_device, imread_rgb, set_seed
from dshift.corruptions import corrupt
from dshift.paths import finetuned_dir, prepared_dir
from dshift.scenarios import SCENARIOS, load_split

AUG_DEFAULT = ["fog", "brightness", "darkness", "contrast", "gaussian_noise", "gaussian_blur"]
ULTRA = {"yolov8s": "yolov8s.pt", "yolov8m": "yolov8m.pt", "rtdetr_l": "rtdetr-l.pt"}


def parse():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scenario", required=True, choices=list(SCENARIOS))
    ap.add_argument("--arch", required=True, choices=[*ULTRA, "fasterrcnn_r50", "retinanet_r50"])
    ap.add_argument("--variant", default="base", choices=["base", "aug", "meteo"],
                    help="meteo : reprend le modèle « base » et le ré-entraîne avec brouillard, pluie et nuit simulés")
    ap.add_argument("--init", default=None, help="poids de départ (défaut : COCO ; variante meteo : le modèle base)")
    ap.add_argument("--from-coco", action="store_true",
                    help="variante meteo : partir des poids COCO (même budget que la phase A) au lieu du modèle base")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--imgsz", type=int, default=960, help="plus grand côté des images d'entraînement (multiple de 32)")
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--n-train", type=int, default=None, help="sous-ensemble du domaine source (défaut : tout)")
    ap.add_argument("--aug-corruptions", nargs="+", default=None,
                    help="perturbations de la variante aug (défaut : liste standard, moins celles qui servent de cible)")
    ap.add_argument("--aug-severities", nargs="+", type=int, default=[1, 2, 3])
    ap.add_argument("--workers", type=int, default=0 if sys.platform.startswith("win") else 2)
    ap.add_argument("--prepare-only", action="store_true", help="prépare le jeu d'entraînement puis s'arrête")
    a = ap.parse_args()
    if a.variant == "meteo":
        a.aug_corruptions = a.aug_corruptions or ["fog", "rain", "darkness"]
        if a.aug_severities == [1, 2, 3]:
            a.aug_severities = [1, 2, 3, 4, 5]
    if a.aug_corruptions is None:
        excl = set(SCENARIOS[a.scenario].get("aug_exclude", []))
        a.aug_corruptions = [c for c in AUG_DEFAULT if c not in excl]
    return a


def prepare(args) -> tuple[Path, int]:
    """Écrit le jeu d'entraînement (images JPEG réduites à `imgsz`, étiquettes YOLO en classes COCO)."""
    root = prepared_dir(args.scenario)
    img_dir, lab_dir = root / "images" / args.variant, root / "labels" / args.variant
    samples = load_split(args.scenario, "train", args.n_train)
    key = json.dumps([len(samples), args.imgsz, args.variant, args.aug_corruptions, args.aug_severities])
    marker = root / f"{args.variant}.done"
    yaml = root / f"{args.variant}.yaml"
    if not (marker.exists() and marker.read_text() == key):
        shutil.rmtree(img_dir, ignore_errors=True)
        shutil.rmtree(lab_dir, ignore_errors=True)
        img_dir.mkdir(parents=True)
        lab_dir.mkdir(parents=True)
        classes = set(SCENARIOS[args.scenario]["classes"])
        rng = random.Random(SEED)
        t0 = time.time()
        for k, s in enumerate(samples):
            img = imread_rgb(s["path"])
            r = min(1.0, args.imgsz / max(img.shape[:2]))
            if r < 1:
                img = cv2.resize(img, (round(img.shape[1] * r), round(img.shape[0] * r)), interpolation=cv2.INTER_AREA)
            job = (rng.choice(args.aug_corruptions), rng.choice(args.aug_severities))  # tiré pour les deux variantes
            if args.variant in ("aug", "meteo") and k % 2:
                img = corrupt(img, job[0], job[1], seed=s["id"])
            cv2.imwrite(str(img_dir / f"{k:06d}.jpg"), cv2.cvtColor(img, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 92])
            lines = []
            for (x, y, w, h), c, ign in zip(s["boxes"], s["classes"], s["ignore"]):
                if c in classes and not ign:
                    lines.append(f"{c} {(x + w / 2) / s['w']:.6f} {(y + h / 2) / s['h']:.6f} {w / s['w']:.6f} {h / s['h']:.6f}")
            (lab_dir / f"{k:06d}.txt").write_text("\n".join(lines))
            if (k + 1) % 500 == 0:
                print(f"[préparation] {k + 1}/{len(samples)} images ({time.time() - t0:.0f} s)", flush=True)
        names = "\n".join(f"  {i}: {n}" for i, n in enumerate(COCO_NAMES))
        yaml.write_text(f"path: {root.as_posix()}\ntrain: images/{args.variant}\nval: images/{args.variant}\nnames:\n{names}\n",
                        encoding="utf-8")
        marker.write_text(key)
        print(f"[préparation] jeu « {args.variant} » : {len(samples)} images dans {img_dir}", flush=True)
    return yaml, len(samples)


def train_ultralytics(args, yaml: Path, run_dir: Path) -> Path:
    from ultralytics import RTDETR, YOLO

    cls = RTDETR if args.arch == "rtdetr_l" else YOLO
    last = run_dir / "weights" / "last.pt"
    dev = get_device()  # "cuda", "cuda:1" (entraînements en parallèle sur plusieurs GPU) ou "cpu"
    common = dict(device=(int(dev.split(":")[1]) if ":" in dev else 0) if dev.startswith("cuda") else "cpu",
                  workers=args.workers)
    if last.exists():
        try:
            print("[entraînement] reprise depuis", last, flush=True)
            cls(str(last)).train(resume=True, **common)
            return last
        except Exception as e:  # noqa: BLE001 — entraînement déjà terminé : rien à reprendre
            print("[entraînement] pas de reprise :", str(e).splitlines()[0])
            return last
    base = Path(args.init) if args.init else WEIGHTS / ULTRA[args.arch]
    if not base.exists():
        sys.exit(f"Poids de départ absents : {base} (python scripts/setup_data.py)")
    cls(str(base)).train(data=str(yaml), epochs=args.epochs, imgsz=args.imgsz, batch=args.batch, seed=SEED, val=False,
                         plots=False, project=str(run_dir.parent), name=run_dir.name, exist_ok=True, deterministic=True,
                         verbose=False, **common)
    return last


def train_torchvision(args, yaml: Path, run_dir: Path) -> Path:
    """Boucle d'entraînement minimale pour Faster R-CNN / RetinaNet (torchvision) : SGD, échauffement, retournement."""
    import torch
    import torchvision.models.detection as tvd

    fn = {"fasterrcnn_r50": "fasterrcnn_resnet50_fpn", "retinanet_r50": "retinanet_resnet50_fpn"}[args.arch]
    torch.hub.set_dir(str(WEIGHTS / "torch_hub"))
    device = get_device()
    model = getattr(tvd, fn)(weights="COCO_V1").to(device).train()
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.SGD(params, lr=0.005, momentum=0.9, weight_decay=1e-4)
    img_dir = yaml.parent / "images" / args.variant
    files = sorted(img_dir.glob("*.jpg"))
    run_dir.mkdir(parents=True, exist_ok=True)
    ckpt = run_dir / "checkpoint.pth"
    start = 0
    if ckpt.exists():
        state = torch.load(ckpt, map_location="cpu", weights_only=True)
        model.load_state_dict(state["model"])
        opt.load_state_dict(state["opt"])
        start = state["epoch"] + 1
        print(f"[entraînement] reprise à l'époque {start + 1}", flush=True)
    scaler = torch.amp.GradScaler(enabled=device.startswith("cuda"))
    rng = random.Random(SEED)
    steps_total = args.epochs * (len(files) // args.batch + 1)
    step = start * (len(files) // args.batch + 1)
    for epoch in range(start, args.epochs):
        order = files[:]
        rng.shuffle(order)
        t0, running = time.time(), 0.0
        for b in range(0, len(order), args.batch):
            images, targets = [], []
            for f in order[b:b + args.batch]:
                img = imread_rgb(f)
                h, w = img.shape[:2]
                rows = [l.split() for l in (yaml.parent / "labels" / args.variant / (f.stem + ".txt")).read_text().splitlines() if l.strip()]
                box = np.array([[(float(r[1]) - float(r[3]) / 2) * w, (float(r[2]) - float(r[4]) / 2) * h,
                                 (float(r[1]) + float(r[3]) / 2) * w, (float(r[2]) + float(r[4]) / 2) * h] for r in rows], np.float32).reshape(-1, 4)
                lab = np.array([COCO80_TO_91[int(r[0])] for r in rows], np.int64)
                if rng.random() < 0.5:  # retournement horizontal
                    img = img[:, ::-1].copy()
                    box[:, [0, 2]] = w - box[:, [2, 0]]
                images.append(torch.from_numpy(img).permute(2, 0, 1).float().div(255).to(device))
                targets.append({"boxes": torch.from_numpy(box).to(device), "labels": torch.from_numpy(lab).to(device)})
            lr = 0.005 * min(1.0, (step + 1) / 300) * (0.1 if step > 0.8 * steps_total else 1.0)
            for g in opt.param_groups:
                g["lr"] = lr
            with torch.autocast(device_type="cuda", enabled=device.startswith("cuda")):
                loss = sum(model(images, targets).values())
            opt.zero_grad()
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            running += float(loss.detach())
            step += 1
        print(f"[entraînement] époque {epoch + 1}/{args.epochs} — perte {running / max(1, len(order) // args.batch):.3f} "
              f"— {time.time() - t0:.0f} s", flush=True)
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "epoch": epoch}, ckpt)
    final = run_dir / "final.pth"
    torch.save(model.state_dict(), final)
    return final


if __name__ == "__main__":
    args = parse()
    set_seed()
    model_id = f"{args.arch}__{args.variant}"
    out = finetuned_dir(args.scenario)
    out.mkdir(parents=True, exist_ok=True)
    ext = ".pt" if args.arch in ULTRA else ".pth"
    target, meta = out / f"{model_id}{ext}", out / f"{model_id}.json"
    if args.prepare_only:
        prepare(args)
        print(f"DONE prepare {args.scenario} {args.variant}")
        sys.exit(0)
    if target.exists() and meta.exists():
        print(f"[entraînement] {model_id} existe déjà pour {args.scenario} : rien à faire")
        sys.exit(0)
    if args.variant == "meteo" and not args.init and not args.from_coco:
        args.init = str(out / f"{args.arch}__base{ext}")
        if not Path(args.init).exists():
            sys.exit(f"Variante meteo : modèle de départ absent ({args.init}). Restaurer la sauvegarde de la phase A.")
    yaml, n = prepare(args)
    t0 = time.time()
    run_dir = out / "runs" / model_id
    weights = train_ultralytics(args, yaml, run_dir) if args.arch in ULTRA else train_torchvision(args, yaml, run_dir)
    shutil.copyfile(weights, target)
    meta.write_text(json.dumps({
        "model_id": model_id, "arch": args.arch, "variant": args.variant, "scenario": args.scenario, "weights": str(target),
        "imgsz": args.imgsz, "epochs": args.epochs, "batch": args.batch, "n_train": n, "seed": SEED, "device": get_device(),
        "aug_corruptions": args.aug_corruptions if args.variant in ("aug", "meteo") else [], "aug_severities": args.aug_severities,
        "init": args.init or "COCO",
        "minutes_this_session": round((time.time() - t0) / 60, 1)}, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"DONE train {model_id} ({(time.time() - t0) / 60:.1f} min)")
