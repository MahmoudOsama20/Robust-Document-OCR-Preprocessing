"""Stage 2c: baselines on the MIDV-500 subsample, field by field.

For every frame (3 per clip) and every Latin-script field fully inside the frame:

  full_raw        Tesseract on the whole raw photo (--psm 3); a field counts as read if it
                  appears anywhere in the page text (best-matching substring). This is the
                  "users upload a photo" situation from the brief.
  oracle_color    card straightened with the *annotated* corners to 300 DPI, each field
                  cropped and read on its own (--psm 7), colour
  oracle_gray     same, grayscale
  detected_color  same as oracle_color but with the corners found by Stage 1 localize();
                  no orientation fix yet (that is Stage 3)

oracle_* bound what preprocessing can gain once geometry is right; detected_color vs
oracle_color is the price of automatic localization.

Writes results/stage2_fields_<split>.csv (one row per frame x field x setting),
results/stage2_frames_<split>.csv and results/stage2_summary_<split>.json.

Run (dev):  uv run python scripts/stage2_baseline.py
Quick try:  uv run python scripts/stage2_baseline.py --types 01_alb_id
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import platform
import sys
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

os.environ.setdefault("OMP_THREAD_LIMIT", "1")   # one thread per Tesseract; we parallelise

import cv2
import numpy as np

from docprep.localize import corner_errors_any_start, localize, quad_iou
from docprep.metrics import best_substring_distance, field_cer, normalize
from docprep.midv import FrameRef, list_frames, load_splits, load_template
from docprep.ocr import ocr, ocr_line, tesseract_langs, tesseract_version
from docprep.paths import RESULTS_DIR
from docprep.rectify import crop_field, field_in_frame, field_on_canvas, rectify
from docprep.stats import cluster_bootstrap_ci

LANG = "eng"
SETTINGS = ("full_raw", "oracle_color", "oracle_gray", "detected_color")
FIELD_COLS = ["setting", "doctype", "frame", "clip", "condition", "device", "field",
              "gt", "pred", "cer", "exact", "conf"]
FRAME_COLS = ["doctype", "frame", "clip", "condition", "device", "n_fields",
              "n_fields_cut_off", "n_fields_nonlatin", "loc_found", "loc_iou",
              "loc_corner_err_mean", "loc_corner_err_max", "loc_seconds", "seconds"]


def run_frame(ref: FrameRef, settings: tuple[str, ...]) -> tuple[dict, list[dict]]:
    t0 = time.perf_counter()
    tpl = load_template(ref.doctype)
    img = ref.image()
    gt_quad = ref.quad()
    fields = [f for f in tpl.fields if f.latin and field_in_frame(f, tpl, gt_quad, img.shape)]
    base = {"doctype": ref.doctype, "frame": ref.name, "clip": ref.clip,
            "condition": ref.condition, "device": ref.device}
    rows: list[dict] = []

    def add(setting: str, field_name: str, gt: str, pred: str, conf: float,
            cer: float | None = None) -> None:
        c = field_cer(pred, gt) if cer is None else cer
        rows.append({**base, "setting": setting, "field": field_name, "gt": gt,
                     "pred": pred, "cer": round(c, 4), "exact": int(c == 0.0),
                     "conf": round(conf, 1)})

    if "full_raw" in settings:
        page = normalize(ocr(img, psm=3, lang=LANG))
        for f in fields:
            target = normalize(f.value)
            d = best_substring_distance(target, page)
            add("full_raw", f.name, f.value, "", -1.0, min(1.0, d / max(len(target), 1)))

    canvases: dict[str, np.ndarray | None] = {}
    if "oracle_color" in settings or "oracle_gray" in settings:
        canvases["oracle_color"] = rectify(img, gt_quad, tpl)
        canvases["oracle_gray"] = cv2.cvtColor(canvases["oracle_color"], cv2.COLOR_BGR2GRAY)

    t_loc = time.perf_counter()
    loc = localize(img)
    loc_seconds = time.perf_counter() - t_loc
    frame_row = {**base, "n_fields": len(fields),
                 "n_fields_cut_off": sum(f.latin for f in tpl.fields) - len(fields),
                 "n_fields_nonlatin": sum(not f.latin for f in tpl.fields),
                 "loc_found": int(loc is not None), "loc_iou": 0.0,
                 "loc_corner_err_mean": "", "loc_corner_err_max": "",
                 "loc_seconds": round(loc_seconds, 3)}
    if loc is not None:
        errs = corner_errors_any_start(loc.quad, gt_quad)
        frame_row.update(loc_iou=round(quad_iou(loc.quad, gt_quad, img.shape), 4),
                         loc_corner_err_mean=round(float(np.mean(errs)), 1),
                         loc_corner_err_max=round(float(np.max(errs)), 1))
    if "detected_color" in settings:
        canvases["detected_color"] = rectify(img, loc.quad, tpl) if loc is not None else None

    for setting in ("oracle_color", "oracle_gray", "detected_color"):
        if setting not in settings:
            continue
        canvas = canvases[setting]
        for f in fields:
            if canvas is None:
                add(setting, f.name, f.value, "", -1.0)
                continue
            text, conf = ocr_line(crop_field(canvas, field_on_canvas(f, tpl)), psm=7, lang=LANG)
            add(setting, f.name, f.value, text, conf)

    frame_row["seconds"] = round(time.perf_counter() - t0, 2)
    return frame_row, rows


def _agg(rows: list[dict]) -> dict:
    cer = [float(r["cer"]) for r in rows]
    exact = [float(r["exact"]) for r in rows]
    clusters = [r["clip"] for r in rows]
    m, lo, hi = cluster_bootstrap_ci(cer, clusters)
    e, elo, ehi = cluster_bootstrap_ci(exact, clusters)
    return {"n_fields": len(rows), "n_clips": len(set(clusters)),
            "mean_cer": round(m, 4), "cer_ci95": [round(lo, 4), round(hi, 4)],
            "exact_rate": round(e, 4), "exact_ci95": [round(elo, 4), round(ehi, 4)]}


def summarise(field_rows: list[dict], frame_rows: list[dict]) -> dict:
    by: dict[str, dict] = {}
    for setting in sorted({r["setting"] for r in field_rows}):
        rs = [r for r in field_rows if r["setting"] == setting]
        groups: dict[str, dict[str, list[dict]]] = defaultdict(lambda: defaultdict(list))
        for r in rs:
            for key in ("condition", "device", "doctype"):
                groups[key][r[key]].append(r)
        by[setting] = {"overall": _agg(rs),
                       **{f"by_{k}": {g: _agg(v) for g, v in sorted(groups[k].items())}
                          for k in ("condition", "device", "doctype")}}
    found = [r for r in frame_rows if r["loc_found"]]
    ious = np.array([float(r["loc_iou"]) for r in frame_rows])
    loc_by_cond = {}
    for cond in sorted({r["condition"] for r in frame_rows}):
        sub = np.array([float(r["loc_iou"]) for r in frame_rows if r["condition"] == cond])
        loc_by_cond[cond] = {"n": int(sub.size), "iou_median": round(float(np.median(sub)), 4),
                             "iou_ge_0.90": round(float(np.mean(sub >= 0.90)), 4)}
    return {
        "settings": by,
        "localization": {
            "n_frames": len(frame_rows), "found_rate": round(len(found) / len(frame_rows), 4),
            "iou_median": round(float(np.median(ious)), 4),
            "iou_ge_0.90": round(float(np.mean(ious >= 0.90)), 4),
            "iou_ge_0.95": round(float(np.mean(ious >= 0.95)), 4),
            "corner_err_mean_px_median": round(float(np.median(
                [float(r["loc_corner_err_mean"]) for r in found])), 1) if found else None,
            "seconds_mean": round(float(np.mean([r["loc_seconds"] for r in frame_rows])), 3),
            "by_condition": loc_by_cond,
        },
        "fields_excluded": {
            "cut_off": int(sum(r["n_fields_cut_off"] for r in frame_rows)),
            "non_latin": int(sum(r["n_fields_nonlatin"] for r in frame_rows)),
        },
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--split", choices=("dev", "test"), default="dev")
    ap.add_argument("--final-test-run", action="store_true",
                    help="required with --split test (AGENTS.md rule 4: test runs once)")
    ap.add_argument("--types", nargs="*", help="subset of the split's doc types")
    ap.add_argument("--settings", nargs="*", default=list(SETTINGS), choices=SETTINGS)
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    ap.add_argument("--tag", default="", help="suffix for output file names")
    args = ap.parse_args(argv)
    if args.split == "test" and not args.final_test_run:
        ap.error("the test split is evaluated once, at the end: add --final-test-run")

    print(f"tesseract {tesseract_version()}  python {platform.python_version()}")
    if LANG not in tesseract_langs():
        raise SystemExit(f"Tesseract language '{LANG}' is not installed")
    types = load_splits()[args.split]
    if args.types:
        bad = sorted(set(args.types) - set(types))
        if bad:
            ap.error(f"not in the {args.split} split: {bad}")
        types = args.types
    frames = list_frames(types)
    if not frames:
        raise SystemExit("no frames found under data/raw/midv500 (run stage2_download.py)")
    settings = tuple(args.settings)
    print(f"{args.split}: {len(types)} doc types, {len(frames)} frames, settings {settings}, "
          f"{args.workers} workers")

    t0 = time.perf_counter()
    field_rows: list[dict] = []
    frame_rows: list[dict] = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futs = {pool.submit(run_frame, f, settings): f for f in frames}
        for i, fut in enumerate(as_completed(futs), 1):
            fr, rows = fut.result()
            frame_rows.append(fr)
            field_rows.extend(rows)
            if i % 25 == 0 or i == len(frames):
                el = time.perf_counter() - t0
                print(f"  {i}/{len(frames)} frames  {el:.0f} s  "
                      f"(~{el / i * (len(frames) - i):.0f} s left)", flush=True)
    key = lambda r: (r["doctype"], r["frame"])  # noqa: E731
    frame_rows.sort(key=key)
    field_rows.sort(key=lambda r: (r["setting"], r["doctype"], r["frame"], r["field"]))

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    sfx = f"{args.split}{'_' + args.tag if args.tag else ''}"
    for name, cols, rows in ((f"stage2_fields_{sfx}.csv", FIELD_COLS, field_rows),
                             (f"stage2_frames_{sfx}.csv", FRAME_COLS, frame_rows)):
        with (RESULTS_DIR / name).open("w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=cols)
            w.writeheader()
            w.writerows(rows)
    summary = {
        "split": args.split, "doctypes": types, "n_frames": len(frames),
        "tesseract": tesseract_version(), "lang": LANG, "python": platform.python_version(),
        "platform": platform.platform(), "seconds": round(time.perf_counter() - t0, 1),
        **summarise(field_rows, frame_rows),
    }
    out = RESULTS_DIR / f"stage2_summary_{sfx}.json"
    out.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    print("\nmean field CER [95% CI]   exact-match rate")
    for s, d in summary["settings"].items():
        o = d["overall"]
        print(f"  {s:15s} {o['mean_cer']:.3f} [{o['cer_ci95'][0]:.3f}, {o['cer_ci95'][1]:.3f}]"
              f"   {o['exact_rate']:.1%}   ({o['n_fields']} fields)")
    loc = summary["localization"]
    print(f"localization: found {loc['found_rate']:.0%}, median IoU {loc['iou_median']:.3f}, "
          f"IoU>=0.90 on {loc['iou_ge_0.90']:.0%} of frames")
    print(f"wrote results/stage2_*_{sfx}.* in {summary['seconds']:.0f} s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
