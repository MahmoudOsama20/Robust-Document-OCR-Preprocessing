"""Gradio-free core of the demo, so it can be tested without a browser.

`run(photo_rgb, doctype)` returns everything the page shows:
    overlay   the photo with the detected card outline
    rectified the card straightened to 300 DPI
    prepared  the image Tesseract actually reads (denoise gate + background division)
    rows      one row per field: name, text, confidence, which reading won
    raw_text  Tesseract on the untouched photo (the "before")
    summary   a short Markdown status line
"""
from __future__ import annotations

import os
import time
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
import pytesseract

from docprep.cli import BLUR_THRESHOLD, read_photo
from docprep.metrics import normalize
from docprep.midv import list_doctypes, load_template

HERE = Path(__file__).resolve().parent
# Space bundle: ./templates; inside the repo: data/raw/midv500; or set DOCPREP_TEMPLATES.
_CANDIDATES = [HERE / "templates", HERE.parent / "data" / "raw" / "midv500"]
TEMPLATES = Path(os.environ.get("DOCPREP_TEMPLATES")
                 or next((p for p in _CANDIDATES if p.is_dir()), _CANDIDATES[0]))
AUTO = "auto (tries every template, slow)"
# Small hosts (Railway free plan): no 'auto' (tries 50 templates, ~25 s and +80 MB) and big photos are
# shrunk. MIDV-500 frames are 1080x1920, so 1920 px keeps the resolution the pipeline was tuned on.
LOW_MEMORY = os.environ.get("DOCPREP_LOW_MEMORY", "") not in ("", "0")
MAX_SIDE = 1920
# Correct matches on the examples score 0.45-0.89; a wrong document type scores near 0.
WEAK_MATCH = 0.15
READING = {"color": "colour crop", "lep_otsu": "Tesseract binarized"}


@lru_cache(maxsize=1)
def doctypes() -> list[str]:
    return list_doctypes(TEMPLATES)


def choices() -> list[str]:
    return doctypes() if LOW_MEMORY else [AUTO, *doctypes()]


def _templates(doctype: str):  # type: ignore[no-untyped-def]
    if doctype == AUTO:
        return [load_template(dt, TEMPLATES) for dt in doctypes()]
    return [load_template(doctype, TEMPLATES)]


def raw_tesseract(photo_bgr: np.ndarray) -> str:
    """The baseline: Tesseract on the whole photo, no preprocessing at all."""
    gray = cv2.cvtColor(photo_bgr, cv2.COLOR_BGR2GRAY)
    text = pytesseract.image_to_string(gray, lang="eng")
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    return "\n".join(lines) if lines else "(Tesseract found no text)"


def _overlay(photo_bgr: np.ndarray, corners: list[list[float]]) -> np.ndarray:
    out = photo_bgr.copy()
    quad = np.round(np.asarray(corners)).astype(np.int32)
    thick = max(3, round(max(out.shape[:2]) / 300))
    cv2.polylines(out, [quad], True, (60, 200, 60), thick, cv2.LINE_AA)
    cv2.circle(out, tuple(int(v) for v in quad[0]), thick * 3, (40, 40, 230), -1, cv2.LINE_AA)
    return out


def _rgb(img: np.ndarray | None) -> np.ndarray | None:
    return None if img is None else cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def run(photo_rgb: np.ndarray | None, doctype: str, with_raw: bool = True) -> dict:
    if photo_rgb is None:
        return {"summary": "Upload a photo or pick an example first.", "overlay": None,
                "rectified": None, "prepared": None, "rows": [], "raw_text": ""}
    if photo_rgb.ndim == 2:
        photo_rgb = cv2.cvtColor(photo_rgb, cv2.COLOR_GRAY2RGB)
    photo = cv2.cvtColor(photo_rgb[..., :3], cv2.COLOR_RGB2BGR)
    scale = MAX_SIDE / max(photo.shape[:2])
    if LOW_MEMORY and scale < 1:
        photo = cv2.resize(photo, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    t0 = time.perf_counter()
    res = read_photo(photo, _templates(doctype))
    raw = raw_tesseract(photo) if with_raw else ""
    if not res["located"]:
        return {"summary": "**Document not found.** Try choosing the document type instead of auto, "
                           "or a photo where the whole card is visible.",
                "overlay": _rgb(photo), "rectified": None, "prepared": None, "rows": [],
                "raw_text": raw}
    images = res.pop("_")
    # MIDV-500 photographs one specimen card per type, so the template's values are the truth
    truth = {f.name: f.value for f in load_template(res["doctype"], TEMPLATES).fields}
    rows, exact = [], 0
    for f in res["fields"]:
        expected = truth.get(f["field"], "")
        ok = normalize(f["text"]) == normalize(expected)
        exact += ok
        rows.append([f["field"], f["text"], expected, "✓" if ok else "✗", f["confidence"],
                     READING.get(f["reading"], f["reading"])])
    notes = []
    if res["template_match"] < WEAK_MATCH:
        notes.append(f"⚠ the card barely matches the **{res['doctype']}** template "
                     f"({res['template_match']}): check the document type, the fields below "
                     "are probably meaningless")
    if res["retake_suggested"]:
        notes.append(f"photo looks blurred (sharpness {res['sharpness']} < {BLUR_THRESHOLD}), "
                     "a retake would likely read better")
    notes.append(f"denoising {'applied' if res['denoised'] else 'skipped'} "
                 f"(noise σ {res['noise_sigma']}, gate {res['noise_threshold']})")
    summary = (f"**{res['doctype']}** · template match {res['template_match']} · "
               f"located by {'keypoints' if res['located_by'] == 'kp' else 'edges'} · "
               f"**{exact}/{len(rows)} fields match the specimen** · {time.perf_counter() - t0:.1f} s  \n" + "; ".join(notes))
    return {"summary": summary, "overlay": _rgb(_overlay(photo, res["corners"])),
            "rectified": _rgb(images["rectified"]), "prepared": _rgb(images["prepared"]),
            "rows": rows, "raw_text": raw}
