from __future__ import annotations

import numpy as np

from docprep.denoise import DENOISERS, denoise, despeckle


def _noisy_card() -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(0)
    clean = np.full((120, 200, 3), 180, np.uint8)
    clean[40:80:8, 20:180] = 30
    noisy = np.clip(clean.astype(np.float32) + rng.normal(0, 15, clean.shape), 0, 255).astype(np.uint8)
    return clean, noisy


def test_every_denoiser_reduces_noise_and_keeps_shape() -> None:
    clean, noisy = _noisy_card()
    err0 = np.abs(noisy.astype(float) - clean).mean()
    for d in DENOISERS:
        out = denoise(noisy, d)
        assert out.shape == noisy.shape and out.dtype == np.uint8
        if d != "none":
            assert np.abs(out.astype(float) - clean).mean() < err0, d


def test_despeckle_removes_small_components_only() -> None:
    b = np.full((50, 50), 255, np.uint8)
    b[5, 5] = 0                       # 1-px speck
    b[20:30, 10:40] = 0               # a stroke
    out = despeckle(b, min_area=6)
    assert out[5, 5] == 255
    assert (out[20:30, 10:40] == 0).all()


def test_estimate_noise_tracks_added_noise() -> None:
    from docprep.denoise import estimate_noise
    rng = np.random.default_rng(1)
    base = np.full((200, 300), 128, np.float32)
    for sigma in (3.0, 8.0, 15.0):
        img = np.clip(base + rng.normal(0, sigma, base.shape), 0, 255).astype(np.uint8)
        assert abs(estimate_noise(img) - sigma) < 0.15 * sigma
