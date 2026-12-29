"""Télécharge Cityscapes et Foggy Cityscapes depuis le site officiel et n'en extrait que ce dont l'étude a besoin.

    python scripts/get_cityscapes.py --dest /kaggle/tmp/cityscapes

Identifiants (compte cityscapes-dataset.com), cherchés dans cet ordre :
    1. variables d'environnement CITYSCAPES_USER et CITYSCAPES_PASS ;
    2. secrets Kaggle du même nom (Add-ons → Secrets) ;
    3. saisie masquée au clavier.
Le mot de passe n'est jamais affiché ni écrit sur le disque.

Ce qui est gardé (≈ 11 Go au lieu de 40) :
    gtFine/{train,val}/*/*_polygons.json           (packageID 1)
    leftImg8bit/{train,val}/*/*.png                (packageID 3)
    leftImg8bit_foggy/val/*/*.png                  (packageID 29, trois densités de brouillard)

Si le serveur accepte les requêtes partielles (HTTP Range), les fichiers voulus sont lus directement dans l'archive
distante : on ne transfère que les parties utiles (≈ 3,5 Go au lieu de 29 pour le brouillard) et rien n'est stocké
en plus. Sinon, chaque archive est téléchargée entière, extraite, puis supprimée avant la suivante.
Relancer la commande reprend là où elle s'était arrêtée (les fichiers déjà extraits sont sautés).
"""
from __future__ import annotations

import argparse
import getpass
import io
import os
import shutil
import sys
import time
import zipfile
from pathlib import Path

import requests

SITE = os.environ.get("CITYSCAPES_SITE", "https://www.cityscapes-dataset.com")  # surcharge : tests
PACKAGES = [  # (packageID, préfixes gardés, suffixe gardé, nombre de fichiers attendu)
    (1, ("gtFine/train/", "gtFine/val/"), "_polygons.json", 3475),
    (3, ("leftImg8bit/train/", "leftImg8bit/val/"), ".png", 3475),
    (29, ("leftImg8bit_foggy/val/",), ".png", 1500),
]
CHUNK = 16 * 2**20


def credentials() -> tuple[str, str]:
    user, pwd = os.environ.get("CITYSCAPES_USER"), os.environ.get("CITYSCAPES_PASS")
    if not (user and pwd):
        try:
            from kaggle_secrets import UserSecretsClient  # type: ignore

            sec = UserSecretsClient()
            user, pwd = sec.get_secret("CITYSCAPES_USER"), sec.get_secret("CITYSCAPES_PASS")
        except Exception:  # noqa: BLE001
            pass
    if not (user and pwd):
        user = input("Identifiant Cityscapes : ")
        pwd = getpass.getpass("Mot de passe Cityscapes : ")
    return user, pwd


def login(sess: requests.Session) -> None:
    user, pwd = credentials()
    sess.get(f"{SITE}/login/", timeout=60)
    r = sess.post(f"{SITE}/login/", data={"username": user, "password": pwd, "submit": "Login"}, timeout=60)
    r.raise_for_status()
    del pwd


class RemoteFile(io.RawIOBase):
    """Fichier distant en lecture seule, accès aléatoire par requêtes HTTP Range, avec tampon de lecture anticipée."""

    def __init__(self, sess: requests.Session, url: str, size: int):
        self.sess, self.url, self.size, self.pos = sess, url, size, 0
        self.buf_start, self.buf = 0, b""
        self.transferred = 0

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, off, whence=0):
        self.pos = off if whence == 0 else self.pos + off if whence == 1 else self.size + off
        return self.pos

    def _fetch(self, start: int, n: int) -> bytes:
        end = min(self.size, start + n) - 1
        for attempt in range(6):
            try:
                r = self.sess.get(self.url, headers={"Range": f"bytes={start}-{end}"}, timeout=120)
                if r.status_code == 206 and len(r.content) == end - start + 1:
                    self.transferred += len(r.content)
                    return r.content
                raise IOError(f"réponse {r.status_code}, {len(r.content)} octets")
            except Exception as e:  # noqa: BLE001
                if attempt == 5:
                    raise
                print(f"  nouvelle tentative ({e})", flush=True)
                time.sleep(5 * (attempt + 1))
        return b""

    def read(self, n=-1):
        if n is None or n < 0:
            n = self.size - self.pos
        n = min(n, self.size - self.pos)
        if n <= 0:
            return b""
        lo, hi = self.buf_start, self.buf_start + len(self.buf)
        if not (lo <= self.pos and self.pos + n <= hi):
            self.buf_start, self.buf = self.pos, self._fetch(self.pos, max(n, CHUNK))
            lo = self.buf_start
        out = self.buf[self.pos - lo:self.pos - lo + n]
        self.pos += len(out)
        return out

    def readinto(self, b):
        data = self.read(len(b))
        b[:len(data)] = data
        return len(data)


def resolve(sess: requests.Session, pid: int) -> tuple[str, int, bool, str]:
    """(adresse finale, taille, requêtes partielles possibles, nom du fichier)."""
    r = sess.get(f"{SITE}/file-handling/?packageID={pid}", headers={"Range": "bytes=0-0"}, stream=True,
                 timeout=120, allow_redirects=True)
    ctype = r.headers.get("Content-Type", "")
    name = r.headers.get("Content-Disposition", "").split("filename=")[-1].strip('"; ') or f"package_{pid}.zip"
    r.close()
    if "html" in ctype:
        sys.exit("Le site a renvoyé une page web au lieu d'une archive : identifiant ou mot de passe refusé, "
                 "ou compte pas encore validé.")
    if r.status_code == 206:
        size = int(r.headers["Content-Range"].split("/")[-1])
        return r.url, size, True, name
    return r.url, int(r.headers.get("Content-Length", 0)), False, name


def extract(z: zipfile.ZipFile, dest: Path, prefixes, suffix) -> int:
    members = [i for i in z.infolist() if i.filename.startswith(prefixes) and i.filename.endswith(suffix)]
    members.sort(key=lambda i: i.header_offset)  # lecture séquentielle de l'archive
    todo = [i for i in members if not ((dest / i.filename).exists() and (dest / i.filename).stat().st_size == i.file_size)]
    print(f"  {len(members)} fichiers utiles, {len(todo)} à extraire", flush=True)
    t0 = time.time()
    for k, i in enumerate(todo, 1):
        target = dest / i.filename
        target.parent.mkdir(parents=True, exist_ok=True)
        tmp = target.with_suffix(target.suffix + ".part")
        with z.open(i) as src, open(tmp, "wb") as out:
            shutil.copyfileobj(src, out, CHUNK)
        tmp.replace(target)
        if k % 250 == 0 or k == len(todo):
            print(f"  {k}/{len(todo)}  ({time.time() - t0:.0f} s)", flush=True)
    return len(members)


def download(sess, url, size, path: Path) -> None:
    done = path.stat().st_size if path.exists() else 0
    if size and done >= size:
        return
    with sess.get(url, headers={"Range": f"bytes={done}-"} if done else {}, stream=True, timeout=120) as r:
        r.raise_for_status()
        mode = "ab" if done and r.status_code == 206 else "wb"
        done = done if mode == "ab" else 0
        t0, last = time.time(), 0.0
        with open(path, mode) as f:
            for block in r.iter_content(CHUNK):
                f.write(block)
                done += len(block)
                if time.time() - last > 30:
                    last = time.time()
                    rate = done / max(1e-6, last - t0) / 2**20
                    print(f"  {done / 2**30:.2f} / {size / 2**30:.2f} Go  ({rate:.1f} Mo/s)", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dest", required=True, help="dossier de destination (sera CITYSCAPES_DIR)")
    ap.add_argument("--tmp", default=None, help="dossier pour les archives entières si le serveur refuse les requêtes partielles")
    ap.add_argument("--packages", nargs="+", type=int, default=[p[0] for p in PACKAGES])
    a = ap.parse_args()
    dest = Path(a.dest)
    dest.mkdir(parents=True, exist_ok=True)
    tmp = Path(a.tmp) if a.tmp else dest.parent / "cityscapes_zips"

    sess = requests.Session()
    sess.headers["User-Agent"] = "Mozilla/5.0 (dataset download script)"
    login(sess)
    print("Identifiants envoyés au site.", flush=True)

    for pid, prefixes, suffix, expected in PACKAGES:
        if pid not in a.packages:
            continue
        have = sum(1 for pre in prefixes for f in (dest / pre).rglob(f"*{suffix}"))
        if have >= expected:
            print(f"\n[{pid}] déjà présent ({have} fichiers) : sauté", flush=True)
            continue
        url, size, ranged, name = resolve(sess, pid)
        print(f"\n[{pid}] {name} : {size / 2**30:.2f} Go — "
              f"{'lecture partielle à distance' if ranged else 'téléchargement complet'}", flush=True)
        t0 = time.time()
        if ranged:
            rf = RemoteFile(sess, url, size)
            with zipfile.ZipFile(rf) as z:
                n = extract(z, dest, prefixes, suffix)
            print(f"  transféré : {rf.transferred / 2**30:.2f} Go en {(time.time() - t0) / 60:.1f} min", flush=True)
        else:
            tmp.mkdir(parents=True, exist_ok=True)
            free = shutil.disk_usage(tmp).free
            if size and free < size * 1.05:
                sys.exit(f"Espace insuffisant dans {tmp} : {free / 2**30:.1f} Go libres pour {size / 2**30:.1f} Go.")
            path = tmp / name
            download(sess, url, size, path)
            with zipfile.ZipFile(path) as z:
                n = extract(z, dest, prefixes, suffix)
            path.unlink()
        flag = "OK" if n == expected else f"ATTENTION : {expected} attendus"
        print(f"  {n} fichiers — {flag}", flush=True)

    print("\nContenu de", dest)
    for d in ["gtFine/train", "gtFine/val", "leftImg8bit/train", "leftImg8bit/val", "leftImg8bit_foggy/val"]:
        n = sum(len(f) for _, _, f in os.walk(dest / d))
        print(f"  {d:24s} {n} fichiers")
    print("Terminé. Utiliser : CITYSCAPES_DIR =", dest)


if __name__ == "__main__":
    main()
