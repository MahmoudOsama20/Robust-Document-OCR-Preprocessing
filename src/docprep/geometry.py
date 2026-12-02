"""Stage 3: precise geometry. Edge-line corner refinement, orientation, template registration,
and a blur score.

Corner refinement
    The Stage 1 quad is typically 25 px off (median), mostly because a polygon fitted to a
    contour cuts the card's rounded corners. Here each side is re-estimated as a straight
    line: along the middle 80% of the side (away from the rounded corners) we sample short
    profiles across the rough edge, keep the strongest gradient peaks in each profile, fit
    a line through them with RANSAC, and refine it by least squares on the inliers. The new
    corners are the intersections of adjacent lines (sub-pixel, unaffected by rounding).

Orientation
    MIDV ground truth quads start at the document's own top-left corner. A detected quad is
    ordered by image position, so the card may come out rotated by 90/180/270 degrees.
    We rectify all four cyclic orderings that give a landscape card and keep the one that best
    matches the document-type template (normalised cross-correlation), with the field
    boxes and photo masked out so personal data plays no part.

Template registration
    After rectification, residual misalignment of a few pixels shifts field crops onto the
    wrong line. We estimate a small homography between the rectified card and its template
    with ECC (Evangelidis & Psarakis, 2008), again with personal regions masked, and accept it
    only if it improves the correlation and moves no corner by more than 4% of the width.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
from numpy.typing import NDArray

from .localize import order_quad
from .midv import MIDV500_DIR, Template
from .rectify import canvas_quad

Quad = NDArray[np.float32]


# --------------------------------------------------------------------------- corners

def _line_intersection(l1: NDArray[np.float64], l2: NDArray[np.float64]) -> NDArray[np.float64]:
    """Intersection of two lines given as (a, b, c) with a*x + b*y + c = 0."""
    p = np.cross(l1, l2)
    return p[:2] / p[2] if abs(p[2]) > 1e-9 else np.array([np.nan, np.nan])


def _fit_line_ransac(pts: NDArray[np.float64], weights: NDArray[np.float64], tol: float,
                     iters: int = 200, seed: int = 0) -> NDArray[np.float64] | None:
    """Line (a, b, c), unit normal, through the weighted-majority of `pts`."""
    if len(pts) < 6:
        return None
    rng = np.random.default_rng(seed)
    best, best_score = None, -1.0
    for _ in range(iters):
        i, j = rng.choice(len(pts), 2, replace=False)
        d = pts[j] - pts[i]
        n = np.array([-d[1], d[0]])
        norm = np.linalg.norm(n)
        if norm < 1e-6:
            continue
        n /= norm
        c = -n @ pts[i]
        inl = np.abs(pts @ n + c) < tol
        score = weights[inl].sum()
        if score > best_score:
            best_score, best = score, inl
    if best is None or best.sum() < 6:
        return None
    # total least squares on the inliers
    p = pts[best]
    mean = p.mean(0)
    _, _, vt = np.linalg.svd(p - mean)
    n = vt[1]
    return np.array([n[0], n[1], -n @ mean])


def refine_corners(image: NDArray[np.uint8], quad: Quad, band: float = 0.06,
                   n_profiles: int = 60, iterations: int = 2) -> Quad:
    """Snap the four sides of `quad` (any start corner) to straight image edges.

    `band` is the half-length of the search profile as a fraction of the side length.
    Returns the refined quad in the same corner order as the input; falls back to the input
    for any side where no reliable line is found.
    """
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
    gray = cv2.GaussianBlur(gray, (5, 5), 0).astype(np.float32)
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    h, w = gray.shape
    q = np.asarray(quad, np.float64).reshape(4, 2).copy()
    centre = q.mean(0)

    for it in range(iterations):
        lines: list[NDArray[np.float64] | None] = []
        for k in range(4):
            a, b = q[k], q[(k + 1) % 4]
            side = b - a
            length = np.linalg.norm(side)
            t = side / max(length, 1e-6)
            n = np.array([-t[1], t[0]])
            if n @ (centre - (a + b) / 2) > 0:          # outward normal
                n = -n
            half = max(6.0, band * length / (it + 1))
            offsets = np.arange(-half, half + 1.0)
            pts: list[NDArray[np.float64]] = []
            wts: list[float] = []
            for s in np.linspace(0.1, 0.9, n_profiles):
                base = a + s * side
                xy = base[None, :] + offsets[:, None] * n[None, :]
                inside = (xy[:, 0] >= 1) & (xy[:, 0] < w - 2) & (xy[:, 1] >= 1) & (xy[:, 1] < h - 2)
                if inside.sum() < len(offsets) * 0.6:
                    continue
                xy, off = xy[inside], offsets[inside]
                mx = cv2.remap(gx, xy[:, 0:1].astype(np.float32), xy[:, 1:2].astype(np.float32),
                               cv2.INTER_LINEAR).ravel()
                my = cv2.remap(gy, xy[:, 0:1].astype(np.float32), xy[:, 1:2].astype(np.float32),
                               cv2.INTER_LINEAR).ravel()
                g = np.abs(mx * n[0] + my * n[1])          # gradient across the edge
                # up to 3 strongest local maxima are candidate edge points
                peaks = [i for i in range(1, len(g) - 1) if g[i] >= g[i - 1] and g[i] >= g[i + 1]]
                peaks = sorted(peaks, key=lambda i: -g[i])[:3]
                for i in peaks:
                    if g[i] < 4.0:
                        continue
                    pts.append(base + off[i] * n)
                    wts.append(float(g[i]))
            line = None
            if pts:
                line = _fit_line_ransac(np.array(pts), np.array(wts), tol=1.5)
            lines.append(line)

        new = q.copy()
        for k in range(4):                               # corner k = side k-1 x side k
            l_prev, l_cur = lines[k - 1], lines[k]
            if l_prev is None or l_cur is None:
                continue
            p = _line_intersection(l_prev, l_cur)
            if np.all(np.isfinite(p)) and np.linalg.norm(p - q[k]) < 0.15 * np.linalg.norm(q[k] - centre):
                new[k] = p
        q = new
    return q.astype(np.float32)


# --------------------------------------------------------------------------- template

@lru_cache(maxsize=None)
def template_gray(doctype: str, size: tuple[int, int],
                  root: Path = MIDV500_DIR) -> NDArray[np.uint8]:
    img = cv2.imread(str(root / doctype / "images" / f"{doctype}.tif"), cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(doctype)
    return cv2.resize(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), size, interpolation=cv2.INTER_AREA)


def static_mask(template: Template, size: tuple[int, int], dilate: float = 0.3) -> NDArray[np.uint8]:
    """255 on the card's static design, 0 on every personal region (fields, photo, signature).

    Only regions annotated as fields are masked; the static labels and background remain,
    which is what a blank specimen of the document type would provide in deployment.
    """
    return _static_mask(template.doctype, template.width, template.height, size, dilate,
                        template.root)


@lru_cache(maxsize=None)
def _static_mask(doctype: str, tw: int, th: int, size: tuple[int, int],
                 dilate: float, root: Path = MIDV500_DIR) -> NDArray[np.uint8]:
    import json
    w, h = size
    sx, sy = w / tw, h / th
    mask = np.full((h, w), 255, np.uint8)
    gt = json.loads((root / doctype / "ground_truth" / f"{doctype}.json")
                    .read_text(encoding="utf-8"))
    for v in gt.values():
        q = np.asarray(v["quad"], np.float32) * [sx, sy]
        pad = dilate * (q[:, 1].max() - q[:, 1].min())
        x0, y0 = np.floor(q.min(0) - pad).astype(int)
        x1, y1 = np.ceil(q.max(0) + pad).astype(int)
        mask[max(0, y0):min(h, y1), max(0, x0):min(w, x1)] = 0
    mask.setflags(write=False)
    return mask


def _ncc(a: NDArray[np.uint8], b: NDArray[np.uint8], mask: NDArray[np.uint8]) -> float:
    m = mask > 0
    x = a[m].astype(np.float32)
    y = b[m].astype(np.float32)
    x -= x.mean()
    y -= y.mean()
    d = np.sqrt((x * x).sum() * (y * y).sum())
    return float((x * y).sum() / d) if d > 0 else 0.0


@dataclass(frozen=True)
class Oriented:
    quad: Quad          # document-ordered corners (TL, TR, BR, BL of the document)
    shift: int          # cyclic shift applied to the image-ordered quad
    score: float        # masked NCC with the template at low resolution


def orient_by_template(image: NDArray[np.uint8], quad: Quad, template: Template,
                       work_width: int = 320) -> Oriented:
    """Choose the cyclic corner order whose rectification best matches the template."""
    q = order_quad(quad)
    ww = work_width
    wh = round(ww * template.height / template.width)
    tpl = template_gray(template.doctype, (ww, wh), template.root)
    mask = static_mask(template, (ww, wh))
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
    best: Oriented | None = None
    for k in range(4):
        cand = np.roll(q, -k, axis=0)
        m = cv2.getPerspectiveTransform(cand, canvas_quad(ww, wh))
        warped = cv2.warpPerspective(gray, m, (ww, wh), flags=cv2.INTER_AREA,
                                     borderMode=cv2.BORDER_REPLICATE)
        s = _ncc(warped, tpl, mask)
        if best is None or s > best.score:
            best = Oriented(cand.astype(np.float32), k, s)
    assert best is not None
    return best


@dataclass(frozen=True)
class Registration:
    warp: NDArray[np.float32]   # 3x3 homography: canvas -> template-aligned canvas
    accepted: bool
    ncc_before: float
    ncc_after: float


def register_to_template(canvas: NDArray[np.uint8], template: Template, max_shift: float = 0.04,
                         work_width: int = 506) -> Registration:
    """ECC homography aligning a rectified card to its (masked) template."""
    h, w = canvas.shape[:2]
    ww = work_width
    wh = round(ww * h / w)
    s = ww / w
    gray = cv2.cvtColor(canvas, cv2.COLOR_BGR2GRAY) if canvas.ndim == 3 else canvas
    src = cv2.resize(gray, (ww, wh), interpolation=cv2.INTER_AREA)
    tpl = template_gray(template.doctype, (ww, wh), template.root)
    mask = static_mask(template, (ww, wh))
    before = _ncc(src, tpl, mask)
    warp = np.eye(3, dtype=np.float32)
    try:
        _, warp = cv2.findTransformECC(tpl.astype(np.float32), src.astype(np.float32), warp,
                                       cv2.MOTION_HOMOGRAPHY,
                                       (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 100, 1e-5),
                                       mask, 5)
    except cv2.error:
        return Registration(np.eye(3, dtype=np.float32), False, before, before)
    aligned = cv2.warpPerspective(src, warp, (ww, wh), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                                  borderMode=cv2.BORDER_REPLICATE)
    after = _ncc(aligned, tpl, mask)
    corners = canvas_quad(ww, wh).reshape(-1, 1, 2)
    moved = cv2.perspectiveTransform(corners, warp).reshape(-1, 2) - corners.reshape(-1, 2)
    ok = after > before + 0.01 and float(np.abs(moved).max()) < max_shift * ww
    # scale the work-resolution homography to full canvas resolution
    sc = np.diag([s, s, 1.0]).astype(np.float32)
    full = np.linalg.inv(sc) @ warp @ sc
    return Registration(full.astype(np.float32) if ok else np.eye(3, dtype=np.float32),
                        ok, before, after)


def apply_registration(canvas: NDArray[np.uint8], reg: Registration) -> NDArray[np.uint8]:
    if not reg.accepted:
        return canvas
    h, w = canvas.shape[:2]
    return cv2.warpPerspective(canvas, reg.warp, (w, h),
                               flags=cv2.INTER_CUBIC | cv2.WARP_INVERSE_MAP,
                               borderMode=cv2.BORDER_REPLICATE)


# --------------------------------------------------------------------------- keypoints

@lru_cache(maxsize=None)
def _template_features(doctype: str, width: int,
                       root: Path = MIDV500_DIR) -> tuple[tuple, NDArray[np.float32], float]:
    from .midv import load_template
    tpl = load_template(doctype, root)
    h = round(width * tpl.height / tpl.width)
    gray = template_gray(doctype, (width, h), root)
    mask = static_mask(tpl, (width, h), dilate=0.15)
    sift = cv2.SIFT_create(nfeatures=3000)
    kps, desc = sift.detectAndCompute(gray, mask)
    return tuple(kps), desc, tpl.width / width


def locate_by_keypoints(image: NDArray[np.uint8], template: Template, tpl_width: int = 800,
                        max_side: int = 1280, ratio: float = 0.75,
                        min_inliers: int = 15) -> tuple[Quad, int] | None:
    """Document quad (template corner order, may lie outside the image) from SIFT matches.

    Keypoints come only from the template's static design (personal regions masked), so the
    match does not rely on the specific person's data. Works when the corners are out of
    frame, where contour methods cannot. Returns (quad, n_inliers) or None.
    """
    kps_t, desc_t, t_scale = _template_features(template.doctype, tpl_width, template.root)
    if desc_t is None or len(kps_t) < min_inliers:
        return None
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
    s = min(1.0, max_side / max(gray.shape))
    small = cv2.resize(gray, None, fx=s, fy=s, interpolation=cv2.INTER_AREA) if s < 1 else gray
    sift = cv2.SIFT_create(nfeatures=6000)
    kps_f, desc_f = sift.detectAndCompute(small, None)
    if desc_f is None or len(kps_f) < min_inliers:
        return None
    matcher = cv2.FlannBasedMatcher({"algorithm": 1, "trees": 5}, {"checks": 64})
    pairs = matcher.knnMatch(desc_t, desc_f, k=2)
    good = [m for m, *rest in pairs if rest and m.distance < ratio * rest[0].distance]
    if len(good) < min_inliers:
        return None
    src = np.float32([kps_t[m.queryIdx].pt for m in good]) * t_scale     # template pixels
    dst = np.float32([kps_f[m.trainIdx].pt for m in good]) / s           # frame pixels
    hmat, inl = cv2.findHomography(src, dst, cv2.USAC_MAGSAC, 6.0, maxIters=5000, confidence=0.999)
    if hmat is None or inl is None or int(inl.sum()) < min_inliers:
        return None
    quad = cv2.perspectiveTransform(template.quad.reshape(-1, 1, 2), hmat).reshape(4, 2)
    if not cv2.isContourConvex(quad.astype(np.float32)):
        return None
    return quad.astype(np.float32), int(inl.sum())


def verify(image: NDArray[np.uint8], quad: Quad, template: Template, work_width: int = 320) -> float:
    """Masked NCC between the card rectified with `quad` (document order) and its template."""
    ww = work_width
    wh = round(ww * template.height / template.width)
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
    m = cv2.getPerspectiveTransform(np.asarray(quad, np.float32), canvas_quad(ww, wh))
    warped = cv2.warpPerspective(gray, m, (ww, wh), flags=cv2.INTER_AREA,
                                 borderMode=cv2.BORDER_REPLICATE)
    return _ncc(warped, template_gray(template.doctype, (ww, wh), template.root),
                static_mask(template, (ww, wh)))


# --------------------------------------------------------------------------- blur

def sharpness(canvas: NDArray[np.uint8]) -> float:
    """Variance of the Laplacian (Pech-Pacheco et al., 2000) on the 300 DPI gray card.

    Computed after rectification so every card is measured at the same physical scale.
    """
    gray = cv2.cvtColor(canvas, cv2.COLOR_BGR2GRAY) if canvas.ndim == 3 else canvas
    return float(cv2.Laplacian(gray, cv2.CV_64F, ksize=3).var())


# --------------------------------------------------------------------------- frozen pipeline

@dataclass(frozen=True)
class Located:
    quad: Quad          # document order (TL, TR, BR, BL of the document)
    source: str         # "kp" or "edge"
    score: float        # masked template correlation


def locate_document(image: NDArray[np.uint8], template: Template) -> Located | None:
    """Frozen Stage 3 geometry (`s3_best`): keypoints and refined edges, keep the candidate
    whose rectification agrees better with the masked template. No ECC."""
    from .localize import localize
    cands: list[Located] = []
    kp = locate_by_keypoints(image, template)
    if kp is not None:
        cands.append(Located(kp[0], "kp", verify(image, kp[0], template)))
    loc = localize(image)
    if loc is not None:
        o = orient_by_template(image, refine_corners(image, loc.quad), template)
        cands.append(Located(o.quad, "edge", verify(image, o.quad, template)))
    if not cands:
        return None
    return max(cands, key=lambda c: (c.score, c.source == "edge"))   # ties -> edge, as in Stage 3
