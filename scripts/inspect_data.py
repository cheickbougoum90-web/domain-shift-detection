"""Décrit le contenu d'un dossier de données (arborescence, nombre de fichiers, début des annotations).
À utiliser quand un scénario reste « absent » : envoyer la sortie pour ajuster le chargeur.

    python scripts/inspect_data.py /kaggle/input/mon-dataset
"""
import json
import sys
from collections import Counter
from pathlib import Path

root = Path(sys.argv[1] if len(sys.argv) > 1 else "data")
if not root.exists():
    sys.exit(f"Dossier introuvable : {root}")
print("Racine :", root.resolve())


def walk(d: Path, depth: int):
    try:
        entries = sorted(d.iterdir())
    except OSError as e:
        print("  " * depth + f"(illisible : {e})")
        return
    files = [e for e in entries if e.is_file()]
    ext = Counter(f.suffix.lower() or "(sans extension)" for f in files)
    if files:
        print("  " * depth + f"[{len(files)} fichiers : " + ", ".join(f"{n} {e}" for e, n in ext.most_common(4)) + f"] ex. {files[0].name}")
    for sub in [e for e in entries if e.is_dir()][:12]:
        print("  " * depth + f"{sub.name}/")
        if depth < 4:
            walk(sub, depth + 1)


walk(root, 1)
print("\nFichiers d'annotations (JSON) :")
for j in sorted(root.rglob("*.json"))[:12]:
    size = j.stat().st_size / 2**20
    with j.open("rb") as f:
        head = f.read(700).decode("utf-8", "replace").replace("\n", " ")
    print(f"  {j.relative_to(root)} — {size:.1f} Mo\n    début : {head[:500]}")
