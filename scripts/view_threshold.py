"""docs/PHASE_E.md rule 2b: derive the `view_err` threshold from simulated steep cards.

20,000 cards with dev proportions and sizes are tilted and turned by up to 50 degrees, seen by a
pinhole camera, and their corners moved by locating errors measured on well-located dev frames.
The threshold is the 95th percentile of `view_err`. Reads dev positions only.
    uv run python scripts/view_threshold.py
"""
from __future__ import annotations

import json

import numpy as np

from docprep.midv import load_template
from docprep.paths import REPO_ROOT
from docprep.route import FOCAL_RANGE, MISLOCATED, view_error

W, H = 1080, 1920


def simulate(aspects: list[float], errors: list[np.ndarray], sizes: list[float], n: int = 20_000,
             max_angle: float = 50.0, seed: int = 0) -> np.ndarray:
    """`errors`: per frame, (located - annotated corners) / diagonal; `sizes`: diagonal / H."""
    rng = np.random.default_rng(seed)
    out: list[float] = []
    while len(out) < n:
        a = aspects[rng.integers(len(aspects))]
        t, p = np.radians(rng.uniform(-max_angle, max_angle, 2))
        focal = float(np.exp(rng.uniform(*np.log(FOCAL_RANGE)))) * H
        rx = np.array([[1, 0, 0], [0, np.cos(t), -np.sin(t)], [0, np.sin(t), np.cos(t)]])
        ry = np.array([[np.cos(p), 0, np.sin(p)], [0, 1, 0], [-np.sin(p), 0, np.cos(p)]])
        c = np.array([[-a / 2, -.5, 0], [a / 2, -.5, 0], [a / 2, .5, 0], [-a / 2, .5, 0]]) @ (rx @ ry).T
        k = rng.integers(len(errors))
        z = focal * np.hypot(a, 1) / (sizes[k] * H)
        if (c[:, 2] + z).min() <= 0.1 * z:
            continue
        q = c[:, :2] / (c[:, 2:] + z) * focal + [W / 2, H / 2]
        q = q + errors[k] * np.linalg.norm(q[2] - q[0])
        out.append(view_error(q, (W, H), a))
    return np.array(out)


def main() -> int:
    frames = {(f := json.loads(line))["id"]: f for line in
              (REPO_ROOT / "dist" / "kaggle" / "frames.jsonl").read_text(encoding="utf-8").splitlines()}
    aspects, errors, sizes = [], [], []
    for line in (REPO_ROOT / "results" / "phase_b" / "loc_signals_dev.jsonl").read_text().splitlines():
        s = json.loads(line)
        if s.get("pack_corner_error") is None or s["pack_corner_error"] > MISLOCATED:
            continue
        f = frames[s["id"]]
        gt = np.array(f["gt_quad"], float)
        diag = float(np.linalg.norm(gt[2] - gt[0]))
        tpl = load_template(f["doctype"])
        aspects.append(tpl.width / tpl.height)
        errors.append((np.array(f["quad"]) - gt) / diag)
        sizes.append(diag / H)
    v = simulate(aspects, errors, sizes)
    print(f"{len(errors)} well-located dev frames; view_err p50 {np.percentile(v, 50):.4f}  "
          f"p95 {np.percentile(v, 95):.4f} (threshold)  p99 {np.percentile(v, 99):.4f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
