from __future__ import annotations

import cv2
import numpy as np

from docprep.localize import ID1_ASPECT, corner_errors, localize, order_quad, quad_iou


def _synthetic_scene(angle: float = 12.0) -> tuple[np.ndarray, np.ndarray]:
    """Light-grey ID-1 card with dark text strokes on a saturated, textured background."""
    rng = np.random.default_rng(0)
    img = np.zeros((960, 720, 3), np.uint8)
    img[:] = (40, 90, 160)                                   # orange-brown 'desk' (BGR)
    img = cv2.add(img, rng.integers(0, 25, img.shape, dtype=np.uint8))
    w = 420
    h = int(w / ID1_ASPECT)
    rect = ((360.0, 480.0), (float(w), float(h)), angle)
    quad = cv2.boxPoints(rect).astype(np.float32)
    cv2.fillPoly(img, [quad.astype(np.int32)], (225, 228, 230))
    for k in range(5):                                       # fake text lines
        y = 430 + 22 * k
        cv2.line(img, (230, y), (470, y + int(np.tan(np.radians(angle)) * 240)), (30, 30, 30), 3)
    return img, quad


def test_order_quad_is_tl_tr_br_bl() -> None:
    q = order_quad(np.array([[10, 10], [0, 10], [10, 0], [0, 0]], np.float32))
    assert q.tolist() == [[0, 0], [10, 0], [10, 10], [0, 10]]


def test_localize_finds_synthetic_card() -> None:
    img, gt = _synthetic_scene()
    loc = localize(img)
    assert loc is not None
    assert quad_iou(loc.quad, gt, img.shape) > 0.9
    assert max(corner_errors(loc.quad, gt)) < 20


def test_localize_returns_none_on_blank_image() -> None:
    assert localize(np.full((600, 400, 3), 128, np.uint8)) is None
