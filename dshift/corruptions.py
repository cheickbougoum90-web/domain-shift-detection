"""Corruptions d'images à 5 niveaux de sévérité (S1..S5), dans l'esprit d'ImageNet-C / COCO-C.

Implémentation autonome (numpy + OpenCV) : le paquet `imagecorruptions` de Michaelis et al. n'est
plus maintenu pour les versions récentes de numpy/scikit-image. Les paramètres de sévérité des
bruits, du contraste, de la luminosité, du JPEG et de la pixellisation reprennent ceux de
Hendrycks & Dietterich (2019) ; flou, brouillard et pluie sont des ré-implémentations simplifiées
(documentées ci-dessous). Toutes les fonctions : image RGB uint8 -> image RGB uint8, déterministes
pour un triplet (image, corruption, sévérité) donné via `seed`.
"""
from __future__ import annotations

import cv2
import numpy as np


def _f(img):
    return img.astype(np.float32) / 255.0


def _u(x):
    return (np.clip(x, 0, 1) * 255.0 + 0.5).astype(np.uint8)


def gaussian_noise(img, s, rng):
    c = [0.08, 0.12, 0.18, 0.26, 0.38][s - 1]
    return _u(_f(img) + rng.normal(0, c, img.shape).astype(np.float32))


def shot_noise(img, s, rng):
    c = [60, 25, 12, 5, 3][s - 1]
    return _u(rng.poisson(_f(img) * c).astype(np.float32) / c)


def gaussian_blur(img, s, rng):
    sigma = [1, 2, 3, 4, 6][s - 1]
    return cv2.GaussianBlur(img, (0, 0), sigma)


def motion_blur(img, s, rng):
    """Flou de bougé linéaire : noyau-ligne de longueur k, orientation aléatoire."""
    k = [7, 11, 15, 21, 29][s - 1]
    angle = rng.uniform(-45, 45)
    kern = np.zeros((k, k), np.float32)
    kern[k // 2, :] = 1.0
    M = cv2.getRotationMatrix2D((k / 2 - 0.5, k / 2 - 0.5), angle, 1.0)
    kern = cv2.warpAffine(kern, M, (k, k))
    kern /= kern.sum()
    return cv2.filter2D(img, -1, kern)


def brightness(img, s, rng):
    c = [0.1, 0.2, 0.3, 0.4, 0.5][s - 1]
    hsv = cv2.cvtColor(_f(img), cv2.COLOR_RGB2HSV)
    hsv[..., 2] = np.clip(hsv[..., 2] + c, 0, 1)
    return _u(cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB))


def darkness(img, s, rng):
    """Sous-exposition (proxy « nuit ») : gain multiplicatif + gamma."""
    gain, gamma = [(0.7, 1.2), (0.55, 1.5), (0.4, 1.8), (0.28, 2.2), (0.18, 2.6)][s - 1]
    return _u(gain * _f(img) ** gamma)


def contrast(img, s, rng):
    c = [0.4, 0.3, 0.2, 0.1, 0.05][s - 1]
    x = _f(img)
    m = x.mean(axis=(0, 1), keepdims=True)
    return _u((x - m) * c + m)


def _plasma(h, w, rng, octaves=6):
    """Bruit fractal multi-octaves dans [0,1] (substitut au plasma diamond-square d'ImageNet-C)."""
    out = np.zeros((h, w), np.float32)
    amp, tot = 1.0, 0.0
    for o in range(octaves):
        n = 2 ** (o + 1)
        g = rng.random((n + 1, n + 1)).astype(np.float32)
        out += amp * cv2.resize(g, (w, h), interpolation=cv2.INTER_CUBIC)
        tot += amp
        amp *= 0.55
    out /= tot
    return (out - out.min()) / (out.max() - out.min() + 1e-8)


def fog(img, s, rng):
    """Brouillard : mélange avec un voile clair modulé par un bruit fractal (densité t)."""
    t = [0.3, 0.45, 0.6, 0.72, 0.85][s - 1]
    x = _f(img)
    h, w = x.shape[:2]
    veil = (0.6 + 0.4 * _plasma(h, w, rng))[..., None]
    alpha = t * veil
    return _u(x * (1 - alpha) + 0.92 * alpha)


def rain(img, s, rng):
    """Pluie : traînées inclinées semi-transparentes + léger voile et assombrissement."""
    density, length, dim = [(0.002, 9, 0.95), (0.004, 13, 0.9), (0.007, 17, 0.85), (0.011, 21, 0.8), (0.016, 27, 0.72)][s - 1]
    x = _f(img)
    h, w = x.shape[:2]
    seeds = (rng.random((h, w)) < density).astype(np.float32)
    kern = np.zeros((length, length), np.float32)
    slant = rng.uniform(-0.35, 0.35)
    for i in range(length):
        j = int(round(length / 2 + (i - length / 2) * slant))
        if 0 <= j < length:
            kern[i, j] = 1.0
    streaks = np.clip(cv2.filter2D(seeds, -1, kern), 0, 1)
    streaks = cv2.GaussianBlur(streaks, (0, 0), 0.6)[..., None]
    x = cv2.blur(x, (3, 3)) * dim + 0.06
    return _u(x * (1 - 0.75 * streaks) + 0.85 * 0.75 * streaks)


def jpeg(img, s, rng):
    q = [25, 18, 15, 10, 7][s - 1]
    ok, enc = cv2.imencode(".jpg", cv2.cvtColor(img, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, q])
    return cv2.cvtColor(cv2.imdecode(enc, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)


def pixelate(img, s, rng):
    c = [0.6, 0.5, 0.4, 0.3, 0.25][s - 1]
    h, w = img.shape[:2]
    small = cv2.resize(img, (max(1, int(w * c)), max(1, int(h * c))), interpolation=cv2.INTER_AREA)
    return cv2.resize(small, (w, h), interpolation=cv2.INTER_NEAREST)


CORRUPTIONS = {
    "gaussian_noise": gaussian_noise,
    "shot_noise": shot_noise,
    "gaussian_blur": gaussian_blur,
    "motion_blur": motion_blur,
    "brightness": brightness,
    "darkness": darkness,
    "contrast": contrast,
    "fog": fog,
    "rain": rain,
    "jpeg": jpeg,
}
# Regroupement utilisé pour l'empreinte de robustesse
GROUPS = {
    "noise": ["gaussian_noise", "shot_noise"],
    "blur": ["gaussian_blur", "motion_blur"],
    "weather": ["fog", "rain"],
    "illumination": ["brightness", "darkness", "contrast"],
    "digital": ["jpeg"],
}
LABEL = {"gaussian_noise": "Bruit gaussien", "shot_noise": "Bruit de grenaille", "gaussian_blur": "Flou gaussien",
         "motion_blur": "Flou de bougé", "brightness": "Luminosité +", "darkness": "Sous-exposition",
         "contrast": "Contraste −", "fog": "Brouillard", "rain": "Pluie", "jpeg": "JPEG", "pixelate": "Pixellisation"}
SEVERITIES = [1, 2, 3, 4, 5]


def corrupt(img: np.ndarray, name: str, severity: int, seed: int) -> np.ndarray:
    """Applique une corruption ; `seed` (typiquement image_id) rend le résultat reproductible."""
    if name == "clean":
        return img
    idx = list(CORRUPTIONS).index(name)
    rng = np.random.default_rng([seed % (2 ** 31), idx, severity])
    return CORRUPTIONS[name](img, severity, rng)
