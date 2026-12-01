from __future__ import annotations

import cv2
import numpy as np

from docprep.evaluation import auc, paired_diff
from docprep.geometry import _fit_line_ransac, _line_intersection, refine_corners, sharpness
from docprep.localize import ID1_ASPECT


def _rounded_card(angle: float = 9.0, radius: int = 28) -> tuple[np.ndarray, np.ndarray]:
    """Light card with rounded corners on a dark textured background; returns image and the
    corners of the card's *straight-edge* rectangle (what refinement should recover)."""
    rng = np.random.default_rng(1)
    img = (rng.integers(20, 60, (900, 1200, 3))).astype(np.uint8)
    w = 640
    h = int(w / ID1_ASPECT)
    card = np.zeros((h + 2, w + 2), np.uint8)
    cv2.rectangle(card, (radius, 0), (w - radius, h), 255, -1)
    cv2.rectangle(card, (0, radius), (w, h - radius), 255, -1)
    for cx, cy in ((radius, radius), (w - radius, radius), (radius, h - radius), (w - radius, h - radius)):
        cv2.circle(card, (cx, cy), radius, 255, -1)
    m = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
    m[:, 2] += (600 - w / 2, 450 - h / 2)
    mask = cv2.warpAffine(card, m, (1200, 900), flags=cv2.INTER_LINEAR)
    img[mask > 127] = (215, 220, 225)
    rect = np.array([[0, 0], [w, 0], [w, h], [0, h]], np.float32)
    corners = cv2.transform(rect[None], m)[0]
    return img, corners


def test_line_fit_and_intersection() -> None:
    xs = np.linspace(0, 100, 50)
    pts = np.c_[xs, 0.5 * xs + 3]
    pts[::10, 1] += 40                                    # outliers
    line = _fit_line_ransac(pts, np.ones(len(pts)), tol=1.0)
    assert line is not None
    assert abs(line @ [10, 8, 1]) < 1e-6 * 100 + 1e-3     # (10, 8) lies on y = 0.5x + 3
    p = _line_intersection(np.array([1.0, 0, -5]), np.array([0, 1.0, -7]))
    assert np.allclose(p, [5, 7])


def test_refine_corners_recovers_straight_edges_of_rounded_card() -> None:
    img, gt = _rounded_card()
    rough = gt + np.array([[18, 14], [-15, 20], [-20, -12], [16, -18]], np.float32)
    err_before = np.linalg.norm(rough - gt, axis=1).mean()
    err_after = np.linalg.norm(refine_corners(img, rough) - gt, axis=1).mean()
    assert err_before > 20
    assert err_after < 3


def test_sharpness_drops_with_blur() -> None:
    rng = np.random.default_rng(0)
    img = (rng.random((300, 400)) > 0.5).astype(np.uint8) * 255
    assert sharpness(img) > 4 * sharpness(cv2.GaussianBlur(img, (9, 9), 3))


def test_auc_and_paired_diff() -> None:
    assert auc([1, 2, 10, 11], [True, True, False, False]) == 1.0
    rows = [{"setting": s, "doctype": "d", "frame": "f", "field": str(i), "clip": "c" + str(i % 2),
             "cer": c} for i in range(4) for s, c in (("a", 0.2), ("b", 0.5))]
    d = paired_diff(rows, "a", "b")
    assert d["n_fields"] == 4 and abs(d["mean_diff"] + 0.3) < 1e-9
