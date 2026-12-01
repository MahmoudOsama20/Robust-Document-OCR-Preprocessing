from __future__ import annotations

import numpy as np

from docprep.fieldocr import OcrOptions, field_type, shape_crop
from docprep.pipeline import NOISE_THRESHOLD, preprocess_canvas


def test_field_type() -> None:
    assert field_type("01-01-1980") == "numeric"
    assert field_type("22.05.1975") == "numeric"
    assert field_type("200000907") == "numeric"
    assert field_type("I05101999Q") == "text"
    assert field_type("Sojli") == "text"
    assert field_type("--") == "text"


def test_config_whitelist_only_for_numeric() -> None:
    o = OcrOptions(whitelist=True, nodict=True, psm13=True)
    psm, extra = o.config("numeric")
    assert psm == 13 and "tessedit_char_whitelist" in extra and "load_system_dawg=0" in extra
    assert "tessedit_char_whitelist" not in o.config("text")[1]
    assert OcrOptions().config("numeric") == (7, "")


def test_shape_crop_scale_and_border() -> None:
    crop = np.full((26, 100, 3), 255, np.uint8)            # box 20 px tall inside 15% padding
    out = shape_crop(crop, 20.0, OcrOptions(scale=40, border=True))
    assert out.shape[0] == round(26 * 2) + 20
    assert shape_crop(crop, 20.0, OcrOptions()) is crop


def test_pipeline_gates_denoising_on_noise() -> None:
    rng = np.random.default_rng(0)
    clean = np.full((200, 300, 3), 200, np.uint8)
    clean[80:120:6, 30:270] = 40
    noisy = np.clip(clean + rng.normal(0, 8, clean.shape), 0, 255).astype(np.uint8)
    pc, pn = preprocess_canvas(clean), preprocess_canvas(noisy)
    assert not pc.denoised and pc.noise_sigma <= NOISE_THRESHOLD
    assert pn.denoised and pn.noise_sigma > NOISE_THRESHOLD
    assert pc.color.shape == (200, 300, 3) and pc.gray.shape == (200, 300)
