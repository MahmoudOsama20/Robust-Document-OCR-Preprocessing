"""Command-line interface: read an ID-card photo with the frozen pipeline.

    uv run docprep read PHOTO --doctype 43_tur_id [--out DIR] [--json]
    uv run docprep read PHOTO --doctype auto          # try every template, keep the best match
    uv run docprep doctypes                           # list available templates

`read` locates the card (Stage 3), straightens it to 300 DPI, applies the noise-gated bilateral
filter and background division (Stages 4-6), reads every Latin-script field with the Stage 7
configuration, and prints the fields. With --out it also writes:
    rectified.png   the straightened card
    prepared.png    the card Tesseract reads (after denoising and background division)
    fields.json     every field: name, text, confidence, which reading won
A sharpness below the Stage 3 blur threshold is reported as a re-capture hint.

Templates (blank specimen + field boxes) come from data/raw/midv500 (or --templates DIR).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np

from . import __version__
from .fieldocr import FINAL_OPTIONS, field_type, read_field
from .geometry import locate_document, sharpness
from .midv import MIDV500_DIR, Template, list_doctypes, load_template
from .pipeline import NOISE_THRESHOLD, preprocess_canvas
from .rectify import field_on_canvas, rectify

BLUR_THRESHOLD = 70.5      # Stage 3, variance of Laplacian on the 300 DPI card


def _templates(root: Path, doctype: str) -> list[Template]:
    if doctype == "auto":
        return [load_template(dt, root) for dt in list_doctypes(root)]
    if not (root / doctype / "ground_truth" / f"{doctype}.json").exists():
        raise SystemExit(f"unknown document type {doctype!r}; see `docprep doctypes`")
    return [load_template(doctype, root)]


def read_photo(image: np.ndarray, templates: list[Template], lang: str = "eng") -> dict:
    """Run the frozen pipeline; returns a JSON-serialisable result (and images under '_')."""
    t0 = time.perf_counter()
    best = None
    for tpl in templates:
        loc = locate_document(image, tpl)
        if loc is not None and (best is None or loc.score > best[1].score):
            best = (tpl, loc)
    if best is None:
        return {"located": False, "seconds": round(time.perf_counter() - t0, 2)}
    tpl, loc = best
    canvas = rectify(image, loc.quad, tpl)
    prep = preprocess_canvas(canvas)
    sharp = sharpness(cv2.cvtColor(canvas, cv2.COLOR_BGR2GRAY))
    fields = []
    for f in tpl.fields:
        if not f.scoreable:
            continue
        text, conf, src = read_field(prep.color, prep.gray, field_on_canvas(f, tpl),
                                     field_type(f.value), FINAL_OPTIONS, lang)
        fields.append({"field": f.name, "text": text, "confidence": round(conf, 1),
                       "reading": src})
    return {
        "located": True, "doctype": tpl.doctype, "template_match": round(loc.score, 3),
        "located_by": loc.source, "corners": np.round(loc.quad, 1).tolist(),
        "noise_sigma": round(prep.noise_sigma, 3), "denoised": prep.denoised,
        "noise_threshold": NOISE_THRESHOLD, "sharpness": round(sharp, 1),
        "retake_suggested": bool(sharp < BLUR_THRESHOLD), "fields": fields,
        "seconds": round(time.perf_counter() - t0, 2),
        "_": {"rectified": canvas, "prepared": prep.color},
    }


def _cmd_read(args: argparse.Namespace) -> int:
    if not args.photo.is_file():
        print(f"no such file: {args.photo}", file=sys.stderr)
        return 1
    image = cv2.imread(str(args.photo), cv2.IMREAD_COLOR)
    if image is None:
        print(f"cannot read image {args.photo}", file=sys.stderr)
        return 1
    result = read_photo(image, _templates(args.templates, args.doctype), args.lang)
    images = result.pop("_", None)
    if args.out and images is not None:
        args.out.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(args.out / "rectified.png"), images["rectified"])
        cv2.imwrite(str(args.out / "prepared.png"), images["prepared"])
        (args.out / "fields.json").write_text(json.dumps(result, indent=2, ensure_ascii=False),
                                              encoding="utf-8")
    if args.json:
        print(json.dumps(result, indent=2, ensure_ascii=False))
    elif not result["located"]:
        print("document not found in the photo")
    else:
        print(f"{result['doctype']}  (template match {result['template_match']}, "
              f"located by {result['located_by']}, {result['seconds']} s)")
        if result["retake_suggested"]:
            print(f"  ! photo looks blurred (sharpness {result['sharpness']} < {BLUR_THRESHOLD}): "
                  "a retake is likely to read better")
        if result["denoised"]:
            print(f"  noise sigma {result['noise_sigma']} > {NOISE_THRESHOLD}: bilateral filter applied")
        for f in result["fields"]:
            print(f"  {f['field']:12s} {f['text']!r:40s} conf {f['confidence']:5.1f}  ({f['reading']})")
        if args.out:
            print(f"wrote {args.out}/rectified.png, prepared.png, fields.json")
    return 0 if result["located"] else 2


def _cmd_doctypes(args: argparse.Namespace) -> int:
    for dt in list_doctypes(args.templates):
        print(dt)
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="docprep", description=f"docprep {__version__}: "
                                 "read ID-card photos with the frozen preprocessing pipeline")
    ap.add_argument("--templates", type=Path, default=MIDV500_DIR,
                    help="folder with <doctype>/images/<doctype>.tif and ground_truth JSON")
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("read", help="locate, clean and read a card photo")
    r.add_argument("photo", type=Path)
    r.add_argument("--doctype", required=True, help="template name, or 'auto' to try all")
    r.add_argument("--out", type=Path, help="folder for rectified.png, prepared.png, fields.json")
    r.add_argument("--json", action="store_true", help="print the full result as JSON")
    r.add_argument("--lang", default="eng")
    r.set_defaults(func=_cmd_read)
    d = sub.add_parser("doctypes", help="list the available document templates")
    d.set_defaults(func=_cmd_doctypes)
    args = ap.parse_args(argv)
    return int(args.func(args))
