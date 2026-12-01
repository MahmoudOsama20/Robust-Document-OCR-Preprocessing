"""Stage 4: grayscale conversion and illumination normalisation, scored field by field.

Geometry is frozen at Stage 3 (`s3_best`): corners are computed once per frame with
docprep.geometry.locate_document and cached in results/geometry_<split>.json, so Stages 4-6
compare methods on identical rectified cards.

  --set real    all dev frames, every setting in docprep.photometric.SETTINGS
  --set stress  frame 15 of every dev clip, each degraded three ways (docprep.stress:
                dim, shadow, both) after rectification; a subset of settings

Decision rule (fixed before the full dev run): a setting replaces the Stage 3 reference
`color` only if its paired CER difference to `color` on the real set has a 95% CI entirely
below 0; among such settings the lowest mean CER wins. (A first draft used `lum` as the
reference; a 3-type trial showed `color` beats `lum`, so the stricter reference was adopted
before any full dev run.) Differences to `lum` are reported too.

Writes results/stage4_{fields,summary}_<set>_<split>.{csv,json}
Run:  uv run python scripts/stage4_photometric.py --set real
      uv run python scripts/stage4_photometric.py --set stress
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import platform
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

os.environ.setdefault("OMP_THREAD_LIMIT", "1")

import cv2
import numpy as np

from docprep.evaluation import by_setting, paired_diff
from docprep.geometry import locate_document
from docprep.metrics import field_cer
from docprep.midv import FrameRef, list_frames, load_splits, load_template
from docprep.ocr import ocr_line, tesseract_langs, tesseract_version
from docprep.paths import RESULTS_DIR
from docprep.photometric import SETTINGS, prepare_canvas, prepare_crop
from docprep.rectify import crop_field, field_in_frame, field_on_canvas, rectify
from docprep.stress import KINDS, apply_stress

LANG = "eng"
STRESS_SETTINGS = ("color", "color_div31", "lum", "lum_div31", "lum_clahe", "maxch_div31")
FIELD_COLS = ["setting", "stress", "doctype", "frame", "clip", "condition", "device", "field",
              "gt", "pred", "cer", "exact", "conf"]


def geometry_cache_path(split: str) -> Path:
    return RESULTS_DIR / f"geometry_{split}.json"


def run_frame(ref: FrameRef, quad_entry: dict | None, stress_kinds: tuple[str, ...],
              settings: tuple[str, ...]) -> tuple[str, dict, list[dict], dict[str, float]]:
    tpl = load_template(ref.doctype)
    img = ref.image()
    gt = ref.quad()
    fields = [f for f in tpl.fields if f.latin and field_in_frame(f, tpl, gt, img.shape)]
    key = f"{ref.doctype}/{ref.name}"
    if quad_entry is None:                       # compute frozen Stage 3 geometry
        loc = locate_document(img, tpl)
        quad_entry = ({"quad": loc.quad.round(3).tolist(), "source": loc.source,
                       "score": round(loc.score, 4)} if loc is not None
                      else {"quad": None, "source": "none", "score": None})
    base = {"doctype": ref.doctype, "frame": ref.name, "clip": ref.clip,
            "condition": ref.condition, "device": ref.device}
    canvas0 = (rectify(img, np.asarray(quad_entry["quad"], np.float32), tpl)
               if quad_entry["quad"] is not None else None)
    rows: list[dict] = []
    prep_ms: dict[str, float] = {}
    for kind in stress_kinds:
        canvas_k = canvas0 if (canvas0 is None or kind == "none") else apply_stress(canvas0, kind, key)
        for s in settings:
            t = time.perf_counter()
            prepared = prepare_canvas(canvas_k, s) if canvas_k is not None else None
            crops = [prepare_crop(crop_field(prepared, field_on_canvas(f, tpl)), s)
                     if prepared is not None else None for f in fields]
            prep_ms[f"{kind}:{s}"] = (time.perf_counter() - t) * 1000
            for f, crop in zip(fields, crops):
                text, conf = ocr_line(crop, psm=7, lang=LANG) if crop is not None else ("", -1.0)
                c = field_cer(text, f.value)
                rows.append({**base, "setting": s, "stress": kind, "field": f.name, "gt": f.value,
                             "pred": text, "cer": round(c, 4), "exact": int(c == 0.0),
                             "conf": round(conf, 1)})
    return key, quad_entry, rows, prep_ms


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--set", choices=("real", "stress"), default="real")
    ap.add_argument("--split", choices=("dev", "test"), default="dev")
    ap.add_argument("--final-test-run", action="store_true")
    ap.add_argument("--types", nargs="*")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    ap.add_argument("--settings", nargs="*", help="subset of settings (default: all for the set)")
    ap.add_argument("--tag", default="")
    args = ap.parse_args(argv)
    if args.split == "test" and not args.final_test_run:
        ap.error("the test split is evaluated once, at the end: add --final-test-run")

    print(f"tesseract {tesseract_version()}  python {platform.python_version()}  "
          f"opencv {cv2.__version__}")
    if LANG not in tesseract_langs():
        raise SystemExit(f"Tesseract language '{LANG}' is not installed")
    types = load_splits()[args.split]
    if args.types:
        bad = sorted(set(args.types) - set(types))
        if bad:
            ap.error(f"not in the {args.split} split: {bad}")
        types = args.types
    frames = list_frames(types)
    if args.set == "stress":
        frames = [f for f in frames if f.name.endswith("_15")]
        kinds, settings = KINDS, STRESS_SETTINGS
    else:
        kinds, settings = ("none",), tuple(SETTINGS)
    if args.settings:
        bad = sorted(set(args.settings) - set(SETTINGS))
        if bad or not {"lum", "color"} <= set(args.settings):
            ap.error(f"unknown settings {bad}; 'color' and 'lum' (references) must be included")
        settings = tuple(args.settings)
    if not frames:
        raise SystemExit("no frames found under data/raw/midv500")

    cache_path = geometry_cache_path(args.split)
    cache: dict[str, dict] = (json.loads(cache_path.read_text(encoding="utf-8"))
                              if cache_path.exists() else {})
    n_cached = sum(f"{f.doctype}/{f.name}" in cache for f in frames)
    print(f"{args.set}/{args.split}: {len(types)} doc types, {len(frames)} frames, "
          f"{len(kinds)} x {len(settings)} settings, {args.workers} workers; "
          f"geometry cached for {n_cached}/{len(frames)} frames")

    t0 = time.perf_counter()
    rows: list[dict] = []
    prep: dict[str, list[float]] = {}
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futs = [pool.submit(run_frame, f, cache.get(f"{f.doctype}/{f.name}"), kinds, settings)
                for f in frames]
        for i, fut in enumerate(as_completed(futs), 1):
            key, entry, r, pm = fut.result()
            cache.setdefault(key, entry)
            rows.extend(r)
            for k, v in pm.items():
                prep.setdefault(k, []).append(v)
            if i % 25 == 0 or i == len(frames):
                el = time.perf_counter() - t0
                print(f"  {i}/{len(frames)} frames  {el:.0f} s  "
                      f"(~{el / i * (len(frames) - i):.0f} s left)", flush=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    cache_path.write_text(json.dumps(dict(sorted(cache.items())), indent=1), encoding="utf-8")
    rows.sort(key=lambda r: (r["stress"], r["setting"], r["doctype"], r["frame"], r["field"]))

    sfx = f"{args.set}_{args.split}{'_' + args.tag if args.tag else ''}"
    with (RESULTS_DIR / f"stage4_fields_{sfx}.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=FIELD_COLS)
        w.writeheader()
        w.writerows(rows)

    per_kind: dict[str, dict] = {}
    for kind in kinds:
        rk = [r for r in rows if r["stress"] == kind]
        settings_summary = by_setting(rk)
        per_kind[kind] = {"settings": settings_summary,
                          "paired_vs_color": {s: paired_diff(rk, s, "color")
                                              for s in settings if s != "color"},
                          "paired_vs_lum": {s: paired_diff(rk, s, "lum")
                                            for s in settings if s != "lum"}}
    decision = None
    if args.set == "real":
        real = per_kind["none"]
        winners = [s for s, d in real["paired_vs_color"].items() if d["ci95"][1] < 0]
        best = min(winners, key=lambda s: real["settings"][s]["overall"]["mean_cer"]) if winners else "color"
        decision = {"rule": "replace color only if paired CER diff CI95 is entirely below 0; "
                            "lowest mean CER among those", "significant_improvements": winners,
                    "chosen": best}
    summary = {
        "set": args.set, "split": args.split, "doctypes": types, "n_frames": len(frames),
        "stress_kinds": list(kinds), "settings": list(settings),
        "tesseract": tesseract_version(), "opencv": cv2.__version__, "lang": LANG,
        "python": platform.python_version(), "platform": platform.platform(),
        "seconds": round(time.perf_counter() - t0, 1),
        "geometry_sources": {s: sum(cache.get(f"{f.doctype}/{f.name}", {}).get("source") == s
                                    for f in frames) for s in ("kp", "edge", "none")},
        "prep_ms_mean": {k: round(float(np.mean(v)), 2) for k, v in sorted(prep.items())},
        "results": per_kind, "decision": decision,
    }
    out = RESULTS_DIR / f"stage4_summary_{sfx}.json"
    out.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    for kind in kinds:
        print(f"\n[{kind}] mean field CER [95% CI]  exact   diff vs color [95% CI]")
        res = per_kind[kind]
        for s in settings:
            o = res["settings"][s]["overall"]
            d = res["paired_vs_color"].get(s)
            dtxt = f"{d['mean_diff']:+.3f} [{d['ci95'][0]:+.3f}, {d['ci95'][1]:+.3f}]" if d else "   (reference)"
            print(f"  {s:13s} {o['mean_cer']:.3f} [{o['cer_ci95'][0]:.3f}, {o['cer_ci95'][1]:.3f}]"
                  f"  {o['exact_rate']:5.1%}   {dtxt}")
    if decision:
        print(f"\ndecision: {decision['chosen']}  (significant: {decision['significant_improvements']})")
    print(f"wrote results/stage4_*_{sfx}.* and {cache_path.name} in {summary['seconds']:.0f} s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
