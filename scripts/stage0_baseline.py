"""Stage 0: raw-photo Tesseract baseline on the MIDV-500 sample frame.

Writes results/stage0_baseline.json. Run: uv run python scripts/stage0_baseline.py
"""
from __future__ import annotations

import json
import platform
import time

import cv2
import numpy as np

from docprep.data import load_sample, load_sample_fields
from docprep.metrics import score_fields
from docprep.ocr import ocr, tesseract_version
from docprep.paths import FIGURES_DIR, RESULTS_DIR


def main() -> None:
    frame = load_sample()
    fields = load_sample_fields()
    h, w = frame.image.shape[:2]
    card_px_wide = float(np.linalg.norm(frame.quad[1] - frame.quad[0]))
    result: dict[str, object] = {
        "frame": frame.name,
        "frame_size_px": [w, h],
        "card_area_fraction": float(cv2.contourArea(frame.quad) / (w * h)),
        "card_width_px": card_px_wide,
        "card_dpi_estimate": card_px_wide / 85.6 * 25.4,
        "tesseract": tesseract_version(),
        "python": platform.python_version(),
        "runs": {},
    }
    runs: dict[str, object] = {}
    for psm in (3, 11):
        t0 = time.perf_counter()
        text = ocr(frame.image, psm=psm)
        runs[f"raw_psm{psm}"] = {**score_fields(text, fields).as_dict(),
                                 "seconds": time.perf_counter() - t0, "text": text}
    result["runs"] = runs

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    out = RESULTS_DIR / "stage0_baseline.json"
    out.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    vis = frame.image.copy()
    cv2.polylines(vis, [frame.quad.astype(np.int32)], True, (0, 0, 255), 6)
    cv2.imwrite(str(FIGURES_DIR / "stage0_input.jpg"), cv2.resize(vis, None, fx=0.4, fy=0.4))
    for k, r in runs.items():
        assert isinstance(r, dict)
        print(f"{k}: mean field CER {r['mean_cer']:.3f}, exact {r['exact_rate']:.0%}")
    print(f"wrote {out.relative_to(RESULTS_DIR.parent)}")


if __name__ == "__main__":
    main()
