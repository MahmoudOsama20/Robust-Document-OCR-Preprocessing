"""Stage 1: card localization on the MIDV-500 sample frame vs its annotated corners.

Writes results/stage1_localization.json and results/figures/stage1_localized.jpg.
Run: uv run python scripts/stage1_localize.py
"""
from __future__ import annotations

import json
import time

import cv2
import numpy as np

from docprep.data import load_sample
from docprep.localize import corner_errors, localize, order_quad, quad_iou
from docprep.paths import FIGURES_DIR, RESULTS_DIR


def main() -> None:
    frame = load_sample()
    t0 = time.perf_counter()
    loc = localize(frame.image)
    seconds = time.perf_counter() - t0
    if loc is None:
        raise SystemExit("no document found")
    errors = corner_errors(loc.quad, frame.quad)
    result = {
        "frame": frame.name,
        "winning_cue": loc.cue,
        "score": loc.score,
        "detected_quad": loc.quad.round(1).tolist(),
        "annotated_quad": order_quad(frame.quad).tolist(),
        "corner_error_px": {k: round(e, 1) for k, e in zip(("TL", "TR", "BR", "BL"), errors)},
        "iou": quad_iou(loc.quad, frame.quad, frame.image.shape),
        "seconds": seconds,
    }
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    out = RESULTS_DIR / "stage1_localization.json"
    out.write_text(json.dumps(result, indent=2), encoding="utf-8")

    vis = frame.image.copy()
    cv2.polylines(vis, [frame.quad.astype(np.int32)], True, (0, 255, 0), 3)
    cv2.polylines(vis, [loc.quad.astype(np.int32)], True, (0, 0, 255), 3)
    cv2.imwrite(str(FIGURES_DIR / "stage1_localized.jpg"),
                cv2.resize(vis[550:1300], None, fx=0.6, fy=0.6))
    print(json.dumps({k: result[k] for k in ("winning_cue", "corner_error_px", "iou", "seconds")}))


if __name__ == "__main__":
    main()
