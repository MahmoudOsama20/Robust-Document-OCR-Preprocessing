"""Stage 5: binarization methods. Input is a gray image with dark text on a light background;
output is uint8 with text = 0 and background = 255 (what Tesseract expects).

Global
    otsu        Otsu (1979): one threshold maximising between-class variance. Applied per
                field crop, so "global" means global within the field.
Local (computed on the whole 300 DPI card with integral images, then cropped)
    adapt_mean  OpenCV adaptiveThreshold, local mean - C
    adapt_gauss OpenCV adaptiveThreshold, Gaussian-weighted local mean - C
    niblack     Niblack (1986): T = m + k * s                       (k < 0)
    sauvola     Sauvola & Pietikainen (2000): T = m * (1 + k * (s / R - 1)),  R = 128
    wolf        Wolf & Jolion (2004): T = (1 - k) m + k M + k (s / R)(m - M),
                M = darkest grey level (1st percentile), R = largest local s in the image
    bradley     Bradley & Roth (2007): black if I < m * (1 - t)
m and s are the mean and standard deviation in a w x w window around the pixel.
Tesseract's own modes (thresholding_method 0 Otsu, 1 Leptonica adaptive Otsu, 2 Sauvola) are
not implemented here: the gray crop is passed and Tesseract thresholds it itself.
"""
from __future__ import annotations

import cv2
import numpy as np
from numpy.typing import NDArray

Gray = NDArray[np.uint8]

# parameter grids searched on the tuning frames (window sizes in px at 300 DPI; Latin
# field boxes are 21-56 px tall). Centred on the optima of a 3-type pilot, whose first grid
# (w 25/51) put most optima on its edge; `at_grid_edge` in the tuning summary flags any
# optimum that still lies on an edge of these grids.
WINDOWS = (15, 25, 41)
GRIDS: dict[str, list[dict]] = {
    "otsu":        [{}],
    "adapt_mean":  [{"w": w, "c": c} for w in WINDOWS for c in (10, 15, 20)],
    "adapt_gauss": [{"w": w, "c": c} for w in WINDOWS for c in (2, 5, 10)],
    "niblack":     [{"w": w, "k": k} for w in WINDOWS for k in (-0.4, -0.6, -0.8)],
    "sauvola":     [{"w": w, "k": k} for w in WINDOWS for k in (0.05, 0.1, 0.2)],
    "wolf":        [{"w": w, "k": k} for w in WINDOWS for k in (0.1, 0.2, 0.35)],
    "bradley":     [{"w": w, "t": t} for w in WINDOWS for t in (0.02, 0.05, 0.10)],
}
# Tesseract-internal thresholding: name -> thresholding_method
TESSERACT_MODES: dict[str, int] = {"tess_otsu": 0, "tess_lep_otsu": 1, "tess_sauvola": 2}
CANVAS_METHODS = ("adapt_mean", "adapt_gauss", "niblack", "sauvola", "wolf", "bradley")


def local_stats(gray: Gray, w: int) -> tuple[NDArray[np.float32], NDArray[np.float32]]:
    """Mean and standard deviation in a w x w window (box filters = integral images)."""
    g = gray.astype(np.float32)
    m = cv2.boxFilter(g, cv2.CV_32F, (w, w), borderType=cv2.BORDER_REFLECT)
    m2 = cv2.boxFilter(g * g, cv2.CV_32F, (w, w), borderType=cv2.BORDER_REFLECT)
    s = np.sqrt(np.maximum(m2 - m * m, 0.0))
    return m, s


def _apply(gray: Gray, thr: NDArray[np.float32]) -> Gray:
    return np.where(gray.astype(np.float32) < thr, 0, 255).astype(np.uint8)


def otsu(gray: Gray) -> Gray:
    _, out = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
    return out


def adapt_mean(gray: Gray, w: int, c: float) -> Gray:
    return cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY,
                                 w | 1, c)


def adapt_gauss(gray: Gray, w: int, c: float) -> Gray:
    return cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY,
                                 w | 1, c)


def niblack(gray: Gray, w: int, k: float) -> Gray:
    m, s = local_stats(gray, w)
    return _apply(gray, m + k * s)


def sauvola(gray: Gray, w: int, k: float, r: float = 128.0) -> Gray:
    m, s = local_stats(gray, w)
    return _apply(gray, m * (1.0 + k * (s / r - 1.0)))


def wolf(gray: Gray, w: int, k: float) -> Gray:
    m, s = local_stats(gray, w)
    lo = float(np.percentile(gray, 1))
    r = max(float(s.max()), 1e-6)
    return _apply(gray, (1.0 - k) * m + k * lo + k * (s / r) * (m - lo))


def bradley(gray: Gray, w: int, t: float) -> Gray:
    m, _ = local_stats(gray, w)
    return _apply(gray, m * (1.0 - t))


FUNCS = {"otsu": otsu, "adapt_mean": adapt_mean, "adapt_gauss": adapt_gauss,
         "niblack": niblack, "sauvola": sauvola, "wolf": wolf, "bradley": bradley}


def binarize(gray: Gray, method: str, params: dict) -> Gray:
    return FUNCS[method](gray, **params)


def config_name(method: str, params: dict) -> str:
    return method + "".join(f"_{k}{v}" for k, v in params.items())
