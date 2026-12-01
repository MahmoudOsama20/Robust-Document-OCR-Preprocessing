from __future__ import annotations

import numpy as np

from docprep.binarize import (CANVAS_METHODS, FUNCS, GRIDS, binarize, config_name, local_stats,
                              otsu)


def _page(shadow: bool = False) -> np.ndarray:
    """Light page with dark text-like strokes; optional dark gradient over the left half."""
    rng = np.random.default_rng(0)
    g = np.full((200, 400), 200, np.float32) + rng.normal(0, 3, (200, 400))
    for y in range(40, 160, 20):
        g[y:y + 4, 30:370:7] = 40                # dashed strokes
    if shadow:
        g[:, :200] *= np.linspace(0.35, 1.0, 200)[None, :]
    return np.clip(g, 0, 255).astype(np.uint8)


def _stroke_mask() -> np.ndarray:
    m = np.zeros((200, 400), bool)
    for y in range(40, 160, 20):
        m[y:y + 4, 30:370:7] = True
    return m


def test_local_stats_match_numpy() -> None:
    g = _page()
    m, s = local_stats(g, 25)
    win = g[100 - 12:100 + 13, 200 - 12:200 + 13].astype(np.float64)
    assert abs(m[100, 200] - win.mean()) < 0.05
    assert abs(s[100, 200] - win.std()) < 0.05


def test_outputs_are_binary_with_dark_text() -> None:
    g = _page()
    strokes = _stroke_mask()
    for method, grid in GRIDS.items():
        out = binarize(g, method, grid[len(grid) // 2]) if method in CANVAS_METHODS else otsu(g)
        assert out.dtype == np.uint8 and set(np.unique(out)) <= {0, 255}, method
        assert (out[strokes] == 0).mean() > 0.9, method          # strokes become black
        assert (out[~strokes] == 255).mean() > 0.8, method       # background mostly white


def test_local_methods_survive_a_shadow_where_global_otsu_fails() -> None:
    g = _page(shadow=True)
    bg = ~_stroke_mask()
    left = np.zeros_like(bg)
    left[:, :120] = True
    otsu_bg_white = (otsu(g)[bg & left] == 255).mean()
    sau_bg_white = (binarize(g, "sauvola", {"w": 25, "k": 0.2})[bg & left] == 255).mean()
    assert sau_bg_white > 0.9
    assert otsu_bg_white < sau_bg_white


def test_config_names_unique_and_funcs_complete() -> None:
    names = [config_name(m, p) for m, grid in GRIDS.items() for p in grid]
    assert len(names) == len(set(names))
    assert set(GRIDS) == set(FUNCS)
