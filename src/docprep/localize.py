"""Stage 1: find the card's four corners in a cluttered camera frame (no learning).

1. Build candidate masks from several cues:
   a. Canny edges on a CLAHE-equalised image (survive dim light)
   b. Canny edges on the plain blurred image (sharp borders)
   c. bright + low-saturation regions (ID plastic), thresholds from the frame's own
      brightness percentiles so exposure does not matter
   d. low saturation only (a shadow darkens a surface but barely changes its colour)
2. Propose 4-sided shapes from each large contour (polygon fits + min-area rectangle).
3. Score proposals: size, convexity, right angles, ID-1 / ID-3 aspect, how well they fill
   their contour, and not glued to the frame border. Return the best.
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np
from numpy.typing import NDArray

ID1_ASPECT: float = 85.60 / 53.98   # ISO/IEC 7810 ID-1 card
ID3_ASPECT: float = 125.0 / 88.0    # ID-3 passport page

Quad = NDArray[np.float32]


def order_quad(pts: NDArray[np.floating]) -> Quad:
    """Order four points as top-left, top-right, bottom-right, bottom-left."""
    p = np.asarray(pts, dtype=np.float32).reshape(4, 2)
    s, d = p.sum(1), np.diff(p, axis=1).ravel()
    return np.array([p[np.argmin(s)], p[np.argmin(d)], p[np.argmax(s)], p[np.argmax(d)]],
                    dtype=np.float32)


def quad_score(quad: Quad, shape: tuple[int, int], fill: float) -> float:
    """Likelihood-style score that `quad` is the document; -1 for impossible shapes."""
    h, w = shape
    q = order_quad(quad)
    if not cv2.isContourConvex(q.astype(np.int32)):
        return -1.0
    frac = cv2.contourArea(q) / (h * w)
    if not 0.05 < frac < 0.92:
        return -1.0
    on_border = int(np.sum((q[:, 0] < 0.01 * w) | (q[:, 0] > 0.99 * w)
                           | (q[:, 1] < 0.01 * h) | (q[:, 1] > 0.99 * h)))
    if on_border >= 2:
        return -1.0
    side_w = (np.linalg.norm(q[1] - q[0]) + np.linalg.norm(q[2] - q[3])) / 2
    side_h = (np.linalg.norm(q[3] - q[0]) + np.linalg.norm(q[2] - q[1])) / 2
    aspect = max(side_w, side_h) / max(min(side_w, side_h), 1.0)
    aspect_pen = min(abs(np.log(aspect / ID1_ASPECT)), abs(np.log(aspect / ID3_ASPECT)))
    angle_pen = 0.0
    for i in range(4):
        v1, v2 = q[i - 1] - q[i], q[(i + 1) % 4] - q[i]
        angle_pen += abs(float(v1 @ v2)) / (np.linalg.norm(v1) * np.linalg.norm(v2) + 1e-6)
    return float(frac * np.exp(-3 * aspect_pen) * np.exp(-1.5 * angle_pen) * fill ** 2)


def candidate_masks(small: NDArray[np.uint8]) -> list[tuple[str, NDArray[np.uint8], int]]:
    """(cue name, binary mask, contour retrieval mode) for every cue."""
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
    sat, val = hsv[..., 1], hsv[..., 2]
    k3 = np.ones((3, 3), np.uint8)
    out: list[tuple[str, NDArray[np.uint8], int]] = []

    eq = cv2.GaussianBlur(cv2.createCLAHE(3.0, (8, 8)).apply(gray), (5, 5), 0)
    for lo, hi in ((40, 120), (80, 200)):
        out.append((f"clahe_edges_{lo}_{hi}",
                    cv2.dilate(cv2.Canny(eq, lo, hi), k3, iterations=2), cv2.RETR_LIST))

    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    med = float(np.median(blur))
    for lo, hi in ((0.66 * med, 1.33 * med), (30.0, 100.0), (50.0, 150.0)):
        out.append((f"edges_{int(lo)}_{int(hi)}",
                    cv2.dilate(cv2.Canny(blur, int(lo), int(hi)), k3, iterations=2), cv2.RETR_LIST))

    for pct in (70, 80, 88):
        m = ((val > np.percentile(val, pct)) & (sat < 70)).astype(np.uint8) * 255
        m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8))
        m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((7, 7), np.uint8))
        out.append((f"bright_p{pct}", m, cv2.RETR_EXTERNAL))

    sat_m, val_m = cv2.medianBlur(sat, 9), cv2.medianBlur(val, 9)
    for st in (40, 60):
        m = ((sat_m < st) & (val_m > np.percentile(val_m, 35))).astype(np.uint8) * 255
        m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8))
        m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((9, 9), np.uint8))
        out.append((f"low_sat_{st}", m, cv2.RETR_EXTERNAL))
    return out


@dataclass(frozen=True)
class Localization:
    quad: Quad                       # full-resolution corners, TL TR BR BL
    contour: NDArray[np.float32]     # full-resolution contour the quad came from
    cue: str
    score: float


def localize(image: NDArray[np.uint8], max_side: int = 800) -> Localization | None:
    """Best document quad in `image`, or None when no plausible candidate exists."""
    scale = max_side / max(image.shape[:2])
    small = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    area = small.shape[0] * small.shape[1]
    best: tuple[float, Quad | None, NDArray[np.int32] | None, str] = (0.0, None, None, "")
    for cue, mask, mode in candidate_masks(small):
        contours, _ = cv2.findContours(mask, mode, cv2.CHAIN_APPROX_NONE)
        for c in sorted(contours, key=cv2.contourArea, reverse=True)[:10]:
            c_area = cv2.contourArea(c)
            if c_area < 0.05 * area:
                continue
            hull = cv2.convexHull(c)
            peri = cv2.arcLength(hull, True)
            proposals = [ap.reshape(4, 2) for eps in (0.01, 0.02, 0.03, 0.05)
                         if len(ap := cv2.approxPolyDP(hull, eps * peri, True)) == 4]
            proposals.append(cv2.boxPoints(cv2.minAreaRect(hull)))
            for prop in proposals:
                fill = min(1.0, c_area / max(cv2.contourArea(order_quad(prop)), 1.0))
                sc = quad_score(prop, small.shape[:2], fill)
                if sc > best[0]:
                    best = (sc, order_quad(prop), c, cue)
    score, quad, contour, cue = best
    if quad is None or contour is None:
        return None
    return Localization(quad=quad / scale,
                        contour=contour.reshape(-1, 2).astype(np.float32) / scale,
                        cue=cue, score=score)


def quad_iou(a: Quad, b: Quad, shape: tuple[int, ...]) -> float:
    m1 = np.zeros(shape[:2], np.uint8)
    m2 = np.zeros(shape[:2], np.uint8)
    cv2.fillPoly(m1, [a.astype(np.int32)], 1)
    cv2.fillPoly(m2, [b.astype(np.int32)], 1)
    union = int((m1 | m2).sum())
    return float((m1 & m2).sum()) / union if union else 0.0


def corner_errors(pred: Quad, gt: Quad) -> list[float]:
    return [float(e) for e in np.linalg.norm(order_quad(pred) - order_quad(gt), axis=1)]


def corner_errors_any_start(pred: Quad, gt: Quad) -> list[float]:
    """Corner errors after matching `pred` to `gt` under the best cyclic shift.

    MIDV quads start at the document's own top-left corner, which can be anywhere in the
    image when the card is rotated; this measures localization without penalising the
    (separate) orientation problem.
    """
    p = np.asarray(pred, np.float32).reshape(4, 2)
    g = np.asarray(gt, np.float32).reshape(4, 2)
    best: list[float] | None = None
    for cand in (p, p[::-1]):
        for k in range(4):
            e = np.linalg.norm(np.roll(cand, k, axis=0) - g, axis=1)
            if best is None or e.mean() < np.mean(best):
                best = [float(x) for x in e]
    assert best is not None
    return best
