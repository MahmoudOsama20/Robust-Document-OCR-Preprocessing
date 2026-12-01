"""Controlled photometric stress applied to a rectified card (Stage 4 'stress' set).

Real MIDV-500 frames contain few hard cast shadows and little true low light, yet those are
the conditions in the brief. These degradations are applied *after* rectification so they
test photometric methods only, with geometry held fixed. Parameters are drawn from a
generator seeded by the frame name, so every method sees exactly the same degraded image.

    dim      gamma 2.2 darkening, gain 0.6, Gaussian sensor noise sigma 6 (low light)
    shadow   a soft-edged cast shadow (gain 0.35) over a random half-plane of the card
    both     dim + shadow
"""
from __future__ import annotations

import zlib

import numpy as np
from numpy.typing import NDArray

KINDS: tuple[str, ...] = ("dim", "shadow", "both")


def rng_for(name: str, kind: str) -> np.random.Generator:
    return np.random.default_rng(zlib.crc32(f"{name}/{kind}".encode()))


def _dim(img: NDArray[np.float32], rng: np.random.Generator) -> NDArray[np.float32]:
    out = 255.0 * (img / 255.0) ** 2.2 * 0.6
    return out + rng.normal(0.0, 6.0, img.shape).astype(np.float32)


def _shadow(img: NDArray[np.float32], rng: np.random.Generator) -> NDArray[np.float32]:
    h, w = img.shape[:2]
    # random line through a point in the central half of the card
    cx, cy = rng.uniform(0.25, 0.75) * w, rng.uniform(0.25, 0.75) * h
    theta = rng.uniform(0, np.pi)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    side = (xx - cx) * np.cos(theta) + (yy - cy) * np.sin(theta)
    soft = 0.02 * max(h, w)
    gain = 0.35 + 0.65 / (1.0 + np.exp(-side / soft))       # 0.35 in shadow, 1.0 outside
    if img.ndim == 3:
        gain = gain[..., None]
    return img * gain


def apply_stress(canvas: NDArray[np.uint8], kind: str, name: str) -> NDArray[np.uint8]:
    if kind not in KINDS:
        raise ValueError(kind)
    rng = rng_for(name, kind)
    img = canvas.astype(np.float32)
    if kind in ("shadow", "both"):
        img = _shadow(img, rng)
    if kind in ("dim", "both"):
        img = _dim(img, rng)
    return np.clip(img, 0, 255).astype(np.uint8)

