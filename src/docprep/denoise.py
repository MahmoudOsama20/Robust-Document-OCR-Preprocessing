"""Stage 6: noise removal.

Denoisers act on the rectified colour card *before* illumination normalisation: background
division divides by the local brightness, so in dark regions it amplifies any noise left in
the image (seen in Stage 4 under dim + shadow).

    none       no filtering
    median3    3 x 3 median per channel: removes isolated outliers, keeps edges
    bilateral  edge-preserving bilateral filter (Tomasi & Manduchi, 1998), d 7,
               sigma colour 30, sigma space 5
    nlm        fast non-local means (Buades, Coll & Morel, 2005), h 6, 7 x 7 patches,
               21 x 21 search window

`despeckle` is a cleanup step for binary images: connected black components smaller than
`min_area` pixels are turned white (the specks adaptive thresholds produce from noise).
"""
from __future__ import annotations

import cv2
import numpy as np
from numpy.typing import NDArray

DENOISERS: tuple[str, ...] = ("none", "median3", "bilateral", "nlm")


def denoise(img: NDArray[np.uint8], name: str) -> NDArray[np.uint8]:
    if name == "none":
        return img
    if name == "median3":
        return cv2.medianBlur(img, 3)
    if name == "bilateral":
        return cv2.bilateralFilter(img, 7, 30, 5)
    if name == "nlm":
        if img.ndim == 3:
            return cv2.fastNlMeansDenoisingColored(img, None, 6, 6, 7, 21)
        return cv2.fastNlMeansDenoising(img, None, 6, 7, 21)
    raise ValueError(f"unknown denoiser {name!r}")


def despeckle(binary: NDArray[np.uint8], min_area: int = 6) -> NDArray[np.uint8]:
    """Remove black (0) connected components with fewer than `min_area` pixels."""
    ink = (binary == 0).astype(np.uint8)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(ink, connectivity=8)
    small = np.zeros(n, bool)
    small[1:] = stats[1:, cv2.CC_STAT_AREA] < min_area
    out = binary.copy()
    out[small[labels]] = 255
    return out


_IMMERKAER = np.array([[1, -2, 1], [-2, 4, -2], [1, -2, 1]], np.float32)


def estimate_noise(gray: NDArray[np.uint8]) -> float:
    """Gaussian noise standard deviation, Immerkaer (1996) "Fast noise variance estimation".

    sigma = sqrt(pi / 2) / (6 (W - 2)(H - 2)) * sum |I * N|, with N the 3 x 3 difference of two
    Laplacians, which cancels image structure of second order and keeps the noise.
    """
    g = gray if gray.ndim == 2 else cv2.cvtColor(gray, cv2.COLOR_BGR2GRAY)
    h, w = g.shape
    conv = cv2.filter2D(g.astype(np.float32), -1, _IMMERKAER)[1:-1, 1:-1]
    return float(np.sqrt(np.pi / 2) * np.abs(conv).sum() / (6.0 * (w - 2) * (h - 2)))


def gated_denoise(img: NDArray[np.uint8], threshold: float, name: str = "bilateral") -> NDArray[np.uint8]:
    """Apply `name` only if the estimated noise exceeds `threshold` (noise-adaptive denoising)."""
    return denoise(img, name) if estimate_noise(img) > threshold else img
