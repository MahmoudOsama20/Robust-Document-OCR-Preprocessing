"""Stage 4: grayscale conversion and illumination normalisation (before any thresholding).

Gray conversion
    color    no conversion: the colour crop goes to Tesseract (Stage 3 reference). On the
             3-type trial it beat `lum` (Tesseract uses the colour channels itself), so it is
             the reference that every setting must beat.
    lum      ITU-R BT.601 luminance (cv2.COLOR_BGR2GRAY); the usual default.
    maxch    max(R, G, B) per pixel (= HSV value). Black ink is dark in every channel, while
             a coloured security background (pink, blue, green guilloche) is bright in at
             least one, so taking the maximum pushes the background towards white.
    adapt    per field crop, the channel among {B, G, R, lum, maxch} whose histogram is best
             split in two by Otsu (largest between-class / total variance). Uses only the image.

Illumination
    divide   (on gray, or on each colour channel for color_div*) background estimate by grey-level closing (removes dark strokes narrower than
             the kernel) smoothed by a median filter; image / background * 255. Flattens
             shadows and vignetting while keeping stroke contrast (a "flat-field" correction;
             the background-surface idea of Gatos, Pratikakis & Perantonis, 2006).
    clahe    contrast-limited adaptive histogram equalisation (Zuiderveld, 1994), 8 x 8 tiles.
    stretch  per-crop linear stretch of the 1st-99th percentile range to 0-255.
"""
from __future__ import annotations

import cv2
import numpy as np
from numpy.typing import NDArray

Gray = NDArray[np.uint8]


def to_gray(bgr: NDArray[np.uint8], mode: str = "lum") -> Gray:
    if bgr.ndim == 2:
        return bgr
    if mode == "lum":
        return cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    if mode == "maxch":
        return bgr.max(axis=2)
    raise ValueError(f"unknown gray mode {mode!r}")


def otsu_separability(gray: Gray) -> float:
    """Otsu's criterion eta = between-class variance / total variance, in [0, 1]."""
    hist = np.bincount(gray.ravel(), minlength=256).astype(np.float64)
    total = hist.sum()
    if total == 0:
        return 0.0
    p = hist / total
    levels = np.arange(256)
    mu_t = (p * levels).sum()
    var_t = (p * (levels - mu_t) ** 2).sum()
    if var_t <= 0:
        return 0.0
    w0 = np.cumsum(p)
    mu = np.cumsum(p * levels)
    with np.errstate(divide="ignore", invalid="ignore"):
        sb = (mu_t * w0 - mu) ** 2 / (w0 * (1 - w0))
    return float(np.nanmax(sb) / var_t)


def adaptive_channel(bgr: NDArray[np.uint8]) -> Gray:
    """The single channel of a crop whose text/background split is cleanest (Otsu eta)."""
    cands = [bgr[..., 0], bgr[..., 1], bgr[..., 2], to_gray(bgr, "lum"), to_gray(bgr, "maxch")]
    return max(cands, key=otsu_separability)


def background_divide(gray: Gray, kernel: int = 31) -> Gray:
    """Divide out a smooth background estimate (dark text on a lighter card assumed)."""
    k = cv2.getStructuringElement(cv2.MORPH_RECT, (kernel, kernel))
    bg = cv2.morphologyEx(gray, cv2.MORPH_CLOSE, k)
    bg = cv2.medianBlur(bg, kernel if kernel % 2 else kernel + 1)
    out = gray.astype(np.float32) / np.maximum(bg.astype(np.float32), 1.0) * 255.0
    return np.clip(out, 0, 255).astype(np.uint8)


def clahe(gray: Gray, clip: float = 2.0, tiles: int = 8) -> Gray:
    return cv2.createCLAHE(clipLimit=clip, tileGridSize=(tiles, tiles)).apply(gray)


def stretch(gray: Gray, lo: float = 1.0, hi: float = 99.0) -> Gray:
    a, b = np.percentile(gray, [lo, hi])
    if b - a < 1:
        return gray
    out = (gray.astype(np.float32) - a) * (255.0 / (b - a))
    return np.clip(out, 0, 255).astype(np.uint8)


# A setting is (gray mode, canvas-level illumination, crop-level illumination).
SETTINGS: dict[str, tuple[str, str, str]] = {
    "color":          ("color", "none", "none"),     # Stage 3 reference: Tesseract converts
    "color_div31":    ("color", "div31", "none"),    # division on each channel
    "color_div61":    ("color", "div61", "none"),
    "lum":            ("lum", "none", "none"),
    "maxch":          ("maxch", "none", "none"),
    "adapt":          ("adapt", "none", "none"),
    "lum_div31":      ("lum", "div31", "none"),
    "lum_div61":      ("lum", "div61", "none"),
    "lum_clahe":      ("lum", "clahe", "none"),
    "lum_stretch":    ("lum", "none", "stretch"),
    "maxch_div31":    ("maxch", "div31", "none"),
}


def prepare_canvas(bgr_canvas: NDArray[np.uint8], setting: str) -> NDArray[np.uint8]:
    """Canvas-level part of a setting. For 'adapt' the colour canvas is returned unchanged
    (the channel is picked per crop)."""
    gray_mode, illum, _ = SETTINGS[setting]
    if gray_mode == "adapt":
        return bgr_canvas
    if gray_mode == "color":
        if illum.startswith("div"):
            k = int(illum[3:])
            return np.dstack([background_divide(bgr_canvas[..., c], k) for c in range(3)])
        return bgr_canvas
    g = to_gray(bgr_canvas, gray_mode)
    if illum.startswith("div"):
        g = background_divide(g, int(illum[3:]))
    elif illum == "clahe":
        g = clahe(g)
    return g


def prepare_crop(crop: NDArray[np.uint8], setting: str) -> NDArray[np.uint8]:
    """Crop-level part of a setting ('color' returns the colour crop unchanged)."""
    gray_mode, _, crop_step = SETTINGS[setting]
    if gray_mode == "color":
        return crop
    g = adaptive_channel(crop) if gray_mode == "adapt" else to_gray(crop, "lum")
    if crop_step == "stretch":
        g = stretch(g)
    return g
