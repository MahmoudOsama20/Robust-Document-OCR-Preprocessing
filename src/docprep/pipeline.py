"""The frozen preprocessing pipeline (decided in Stages 3-6, see docs/PROGRESS.md).

    photo -> locate document (keypoints / refined edges, Stage 3) -> rectify to 300 DPI
          -> bilateral filter only if the card is noisy (Immerkaer sigma > 1.762, Stage 6b)
          -> background division on each colour channel, 31 px (Stage 4)
          -> field crops -> Tesseract (its own thresholding; no external binarization, Stage 6)

`tess_lep_otsu_canvas` gives the gray variant used by the Stage 7 confidence ensemble
(the same steps, luminance instead of colour, read with Tesseract thresholding_method=1).
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np
from numpy.typing import NDArray

from .denoise import denoise, estimate_noise
from .geometry import locate_document
from .midv import Template
from .photometric import prepare_canvas
from .rectify import rectify

NOISE_THRESHOLD: float = 1.762     # Stage 6b, set on the tuning frames
DENOISER: str = "bilateral"


@dataclass(frozen=True)
class Prepared:
    color: NDArray[np.uint8]       # colour card after gated denoising + division (OCR input)
    gray: NDArray[np.uint8]        # luminance variant (for Tesseract thresholding_method=1)
    noise_sigma: float
    denoised: bool


def preprocess_canvas(canvas: NDArray[np.uint8]) -> Prepared:
    """Steps after rectification, on a 300 DPI colour card."""
    sigma = estimate_noise(cv2.cvtColor(canvas, cv2.COLOR_BGR2GRAY))
    noisy = sigma > NOISE_THRESHOLD
    den = denoise(canvas, DENOISER) if noisy else canvas
    return Prepared(prepare_canvas(den, "color_div31"), prepare_canvas(den, "lum_div31"),
                    sigma, noisy)


def preprocess_photo(image: NDArray[np.uint8], template: Template) -> tuple[Prepared, NDArray[np.float32]] | None:
    """Full pipeline from a camera photo; None if the document is not found."""
    loc = locate_document(image, template)
    if loc is None:
        return None
    return preprocess_canvas(rectify(image, loc.quad, template)), loc.quad
