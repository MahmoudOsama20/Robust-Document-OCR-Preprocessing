from __future__ import annotations

import numpy as np

from docprep.photometric import (SETTINGS, adaptive_channel, background_divide, otsu_separability,
                                 prepare_canvas, prepare_crop, stretch, to_gray)
from docprep.stress import KINDS, apply_stress


def _text_on_pink(shadow: bool = False) -> np.ndarray:
    """Black 'strokes' on a pink card (BGR), optionally with a dark shadow on the left half."""
    img = np.zeros((120, 300, 3), np.uint8)
    img[:] = (190, 170, 245)                       # pink: high R, lower G/B
    img[40:80:6, 20:280] = (20, 20, 20)            # thin dark lines
    if shadow:
        img[:, :150] = (img[:, :150].astype(np.float32) * 0.4).astype(np.uint8)
    return img


def test_maxch_brightens_coloured_background_keeps_ink() -> None:
    img = _text_on_pink()
    lum, mx = to_gray(img, "lum"), to_gray(img, "maxch")
    assert mx[0, 0] > lum[0, 0]                     # background lighter
    assert mx[40, 50] == lum[40, 50] == 20          # ink unchanged


def test_background_divide_removes_shadow_step() -> None:
    g = to_gray(_text_on_pink(shadow=True), "lum")
    out = background_divide(g, 31)
    bg_left, bg_right = out[10, 60], out[10, 240]
    assert abs(int(bg_left) - int(bg_right)) < 15          # flat background after division
    assert out[40, 60] < 120 and out[40, 240] < 120        # strokes still dark on both sides


def test_otsu_separability_and_adaptive_channel() -> None:
    two = np.r_[np.zeros(500), np.full(500, 255)].astype(np.uint8)
    assert otsu_separability(two) > 0.99
    assert otsu_separability(np.full(100, 7, np.uint8)) == 0.0
    ch = adaptive_channel(_text_on_pink())
    assert ch.ndim == 2 and otsu_separability(ch) >= otsu_separability(to_gray(_text_on_pink()))


def test_stretch_maps_percentiles_to_full_range() -> None:
    g = np.linspace(100, 150, 1000).astype(np.uint8).reshape(20, 50)
    out = stretch(g)
    assert out.min() == 0 and out.max() == 255


def test_every_setting_produces_gray_crops() -> None:
    img = _text_on_pink(shadow=True)
    for s in SETTINGS:
        crop = prepare_crop(prepare_canvas(img, s)[30:90, 10:290], s)
        assert crop.dtype == np.uint8 and crop.ndim == (3 if s.startswith("color") else 2)


def test_stress_is_deterministic_and_darkens() -> None:
    img = _text_on_pink()
    for k in KINDS:
        a, b = apply_stress(img, k, "f1"), apply_stress(img, k, "f1")
        assert np.array_equal(a, b)
        assert a.mean() < img.mean()
    assert not np.array_equal(apply_stress(img, "shadow", "f1"), apply_stress(img, "shadow", "f2"))


def test_color_division_flattens_each_channel() -> None:
    out = prepare_canvas(_text_on_pink(shadow=True), "color_div31")
    assert out.shape == (120, 300, 3)
    assert np.abs(out[10, 60].astype(int) - out[10, 240].astype(int)).max() < 15
