"""Télécharge les poids pré-entraînés, le code des modèles tiers et KITTI (≈ 2 Go ; ≈ 1 Go avec --minimal).

    python scripts/setup_data.py              # tout ce qui se télécharge sans inscription
    python scripts/setup_data.py --minimal    # niveau 1 seulement : YOLOv8-M, RT-DETR-L et KITTI
    python scripts/setup_data.py --only weights

Cityscapes, Foggy Cityscapes et BDD100K demandent une inscription : voir le README (section « Données »).
Fonctionne sur Windows, Linux, macOS, Colab et Kaggle ; les fichiers déjà présents sont conservés.
"""
import argparse
import hashlib
import shutil
import subprocess
import sys
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from dshift.config import DATA, THIRD_PARTY as TP, WEIGHTS  # noqa: E402
UA = "https://github.com/ultralytics/assets/releases/download"
RTDETR_COMMIT = "df2a96c8c3a098567a1149bf0248da6efe6d495d"
DETR_COMMIT = "29901c51d7fe8712168b8d0d64351170bc0f83e0"
TV = "https://download.pytorch.org/models"
WEIGHT_FILES = {  # nom : (URL, début du SHA-256 attendu)
    "yolov8s.pt": (f"{UA}/v8.3.0/yolov8s.pt", "1f47a78bf100391c"),
    "rtdetr-l.pt": (f"{UA}/v8.3.0/rtdetr-l.pt", "6de60b10d4bc566f"),
    "yolov8m.pt": (f"{UA}/v8.3.0/yolov8m.pt", "5d4a90cdc7a21786"),
    "rtdetr_r18vd_dec3_6x_coco_from_paddle.pth": (
        "https://github.com/lyuwenyu/storage/releases/download/v0.1/rtdetr_r18vd_dec3_6x_coco_from_paddle.pth", "3ba8b5c909c9a1c4"),
    "rtdetr_r50vd_6x_coco_from_paddle.pth": (
        "https://github.com/lyuwenyu/storage/releases/download/v0.1/rtdetr_r50vd_6x_coco_from_paddle.pth", "dfaafa5a3d29958a"),
    "torch_hub/checkpoints/retinanet_resnet50_fpn_coco-eeacb38b.pth": (f"{TV}/retinanet_resnet50_fpn_coco-eeacb38b.pth", "eeacb38b7cec8cf9"),
    "torch_hub/checkpoints/fasterrcnn_resnet50_fpn_coco-258fb6c6.pth": (f"{TV}/fasterrcnn_resnet50_fpn_coco-258fb6c6.pth", "258fb6c638b15964"),
    "torch_hub/checkpoints/fasterrcnn_mobilenet_v3_large_fpn-fb6a3cc7.pth": (
        f"{TV}/fasterrcnn_mobilenet_v3_large_fpn-fb6a3cc7.pth", "fb6a3cc702b1df54"),
    "detr-r50-e632da11.pth": ("https://dl.fbaipublicfiles.com/detr/detr-r50-e632da11.pth", "e632da11ec76ae67"),
    "rf-detr-base-coco.pth": ("https://storage.googleapis.com/rfdetr/rf-detr-base-coco.pth", "d8f70210e425a4a4"),
}


def download(url: str, dest: Path) -> Path:
    if dest.exists() and dest.stat().st_size > 0:
        print("  déjà présent :", dest)
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    print("  téléchargement :", url)
    req = urllib.request.Request(url, headers={"User-Agent": "python-urllib"})
    with urllib.request.urlopen(req) as r, tmp.open("wb") as f:
        total, done = int(r.headers.get("Content-Length") or 0), 0
        while chunk := r.read(1 << 20):
            f.write(chunk)
            done += len(chunk)
            if total:
                sys.stdout.write(f"\r    {done / 2**20:7.0f} / {total / 2**20:.0f} Mo")
                sys.stdout.flush()
    print()
    tmp.replace(dest)
    return dest


def unzip(archive: Path, dest: Path, marker: Path) -> None:
    if marker.exists():
        print("  déjà extrait :", marker)
        return
    print("  extraction :", archive.name)
    dest.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(archive) as z:
        z.extractall(dest)


def sha16(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        while b := f.read(1 << 20):
            h.update(b)
    return h.hexdigest()[:16]


def get_weights():
    print("[poids]")
    for name, (url, sha) in WEIGHT_FILES.items():
        p = download(url, WEIGHTS / name)
        got = sha16(p)
        print(f"  {name} : sha256 {got} {'OK' if got == sha else '!! différent de la référence ' + sha}")


def clone(label: str, repo: str, commit: str, target: Path, marker: Path) -> None:
    print(f"[code {label}]")
    if marker.exists():
        print("  déjà présent :", target)
        return
    TP.mkdir(parents=True, exist_ok=True)
    if shutil.which("git"):  # voie normale : clone puis retour au commit utilisé pour le rapport
        try:
            subprocess.run(["git", "clone", "--quiet", f"https://github.com/{repo}", str(target)], check=True)
            subprocess.run(["git", "-C", str(target), "checkout", "--quiet", commit], check=True)
            print("  cloné :", target, "@", commit[:7])
            return
        except subprocess.CalledProcessError:
            shutil.rmtree(target, ignore_errors=True)
            print("  git a échoué, essai par archive zip")
    z = download(f"https://github.com/{repo}/archive/{commit}.zip", TP / f"{target.name}.zip")
    with zipfile.ZipFile(z) as f:
        f.extractall(TP)
    (TP / f"{repo.split('/')[1]}-{commit}").rename(target)
    z.unlink()


def get_rtdetr():
    clone("RT-DETR officiel", "lyuwenyu/RT-DETR", RTDETR_COMMIT, TP / "RT-DETR", TP / "RT-DETR/rtdetr_pytorch/src")


def get_detr():
    clone("DETR officiel", "facebookresearch/detr", DETR_COMMIT, TP / "detr", TP / "detr/models/detr.py")


def get_kitti():
    print("[KITTI]")
    z = download(f"{UA}/v0.0.0/kitti.zip", DATA / "kitti.zip")
    unzip(z, DATA / "kitti", DATA / "kitti/images/val")


MINIMAL = {"yolov8m.pt", "rtdetr-l.pt"}
STEPS = {"weights": get_weights, "rtdetr": get_rtdetr, "detr": get_detr, "kitti": get_kitti}
if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="+", choices=list(STEPS), default=None)
    ap.add_argument("--minimal", action="store_true", help="niveau 1 uniquement (YOLOv8-M, RT-DETR-L, KITTI)")
    a = ap.parse_args()
    if a.minimal:
        for k in [k for k in WEIGHT_FILES if k not in MINIMAL]:
            del WEIGHT_FILES[k]
    for k in a.only or (["weights", "kitti"] if a.minimal else list(STEPS)):
        STEPS[k]()
    print("Terminé. Vérifier ensuite : python scripts/check_install.py")
