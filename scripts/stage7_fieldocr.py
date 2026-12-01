"""Stage 7: field-level OCR configuration on top of the frozen preprocessing.

Preprocessing is fixed (docprep.pipeline): Stage 3 geometry (cached, results/geometry_dev.json)
-> [stress] -> noise-gated bilateral -> background division per colour channel.
Only the way Tesseract reads each crop changes (docprep.fieldocr.OcrOptions).

(`nodict` from docprep.fieldocr is not screened: on Tesseract 5 the dictionary switches
load_system_dawg / load_freq_dawg are init-only, and passed with -c or a config file they gave
identical output on every field of a 3-type pilot.)

Phase screen: frame 05 of the Stage 5/6 tuning half (175 frames), real + dim. Each option on
its own vs `base` (--psm 7, colour crop). Rule declared before running:
    an option passes if its paired CER difference to base has an upper 95% bound < +0.005 on
    real frames, the mean of its (real, dim) differences is < 0, and at least one of the two
    CIs lies entirely below 0. scale40 / scale60 are exclusive (lower mean wins);
    `ensemble` (two reads per field) is judged by the same rule.
Phase confirm: frames 15 + 25 of all dev clips (real) and frame 15 of the tuning half under
dim / shadow / dim + shadow. `base` vs `combined` (base + all passing options). Rule:
    combined is adopted if its paired difference to base has an upper 95% bound < +0.005 on
    real frames and its mean of the four CERs is lower than base's.

Run:  uv run python scripts/stage7_fieldocr.py --phase all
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
from dataclasses import asdict, replace

os.environ.setdefault("OMP_THREAD_LIMIT", "1")

import cv2
import numpy as np

from docprep.evaluation import by_setting, paired_diff
from docprep.fieldocr import OcrOptions, field_type, read_field
from docprep.geometry import locate_document
from docprep.metrics import field_cer
from docprep.midv import FrameRef, list_frames, load_splits, load_template
from docprep.ocr import tesseract_langs, tesseract_version
from docprep.paths import RESULTS_DIR
from docprep.pipeline import preprocess_canvas
from docprep.rectify import field_in_frame, field_on_canvas, rectify
from docprep.stress import KINDS, apply_stress

LANG = "eng"
SCREEN_OPTIONS: dict[str, OcrOptions] = {
    "base": OcrOptions(name="base"),
    "whitelist": OcrOptions(whitelist=True, name="whitelist"),
    "psm13": OcrOptions(psm13=True, name="psm13"),
    "scale40": OcrOptions(scale=40, name="scale40"),
    "scale60": OcrOptions(scale=60, name="scale60"),
    "border": OcrOptions(border=True, name="border"),
    "ensemble": OcrOptions(ensemble=True, name="ensemble"),
}
FIELD_COLS = ["setting", "stress", "doctype", "frame", "clip", "condition", "device", "field",
              "ftype", "gt", "pred", "cer", "exact", "conf", "source"]


def half_clips(frames: list[FrameRef], suffix: str) -> list[FrameRef]:
    types = sorted({f.doctype for f in frames})
    phone = {dt: ("A" if i % 2 == 0 else "S") for i, dt in enumerate(types)}
    return [f for f in frames if f.name.endswith(suffix) and f.name[1] == phone[f.doctype]]


def run_frame(ref: FrameRef, quad_entry: dict | None, options: dict[str, OcrOptions],
              kinds: tuple[str, ...]) -> tuple[str, dict, list[dict]]:
    tpl = load_template(ref.doctype)
    img = ref.image()
    gt = ref.quad()
    fields = [f for f in tpl.fields if f.latin and field_in_frame(f, tpl, gt, img.shape)]
    key = f"{ref.doctype}/{ref.name}"
    if quad_entry is None:
        loc = locate_document(img, tpl)
        quad_entry = ({"quad": loc.quad.round(3).tolist(), "source": loc.source,
                       "score": round(loc.score, 4)} if loc is not None
                      else {"quad": None, "source": "none", "score": None})
    base = {"doctype": ref.doctype, "frame": ref.name, "clip": ref.clip,
            "condition": ref.condition, "device": ref.device}
    canvas0 = (rectify(img, np.asarray(quad_entry["quad"], np.float32), tpl)
               if quad_entry["quad"] is not None else None)
    rows: list[dict] = []
    for kind in kinds:
        prep = None
        if canvas0 is not None:
            canvas = canvas0 if kind == "none" else apply_stress(canvas0, kind, key)
            prep = preprocess_canvas(canvas)
        for name, opts in options.items():
            for f in fields:
                ft = field_type(f.value)
                if prep is None:
                    text, conf, src = "", -1.0, "none"
                else:
                    text, conf, src = read_field(prep.color, prep.gray, field_on_canvas(f, tpl),
                                                 ft, opts, LANG)
                c = field_cer(text, f.value)
                rows.append({**base, "setting": name, "stress": kind, "field": f.name, "ftype": ft,
                             "gt": f.value, "pred": text, "cer": round(c, 4),
                             "exact": int(c == 0.0), "conf": round(conf, 1), "source": src})
    return key, quad_entry, rows


def run(frames: list[FrameRef], options: dict[str, OcrOptions], kinds: tuple[str, ...],
        cache: dict, workers: int, label: str) -> list[dict]:
    print(f"\n== {label}: {len(frames)} frames x {len(kinds)} condition(s) x {len(options)} settings")
    t0 = time.perf_counter()
    rows: list[dict] = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futs = [pool.submit(run_frame, f, cache.get(f"{f.doctype}/{f.name}"), options, kinds)
                for f in frames]
        for i, fut in enumerate(as_completed(futs), 1):
            key, entry, r = fut.result()
            cache.setdefault(key, entry)
            rows.extend(r)
            if i % 25 == 0 or i == len(frames):
                el = time.perf_counter() - t0
                print(f"  {i}/{len(frames)} frames  {el:.0f} s  "
                      f"(~{el / i * (len(frames) - i):.0f} s left)", flush=True)
    rows.sort(key=lambda r: (r["stress"], r["setting"], r["doctype"], r["frame"], r["field"]))
    return rows


def write_rows(name: str, rows: list[dict]) -> None:
    with (RESULTS_DIR / name).open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=FIELD_COLS)
        w.writeheader()
        w.writerows(rows)


def mean_cer(rows: list[dict], setting: str) -> float:
    v = [float(r["cer"]) for r in rows if r["setting"] == setting]
    return float(np.mean(v)) if v else float("nan")


def meta(t0: float) -> dict:
    return {"tesseract": tesseract_version(), "opencv": cv2.__version__, "lang": LANG,
            "python": platform.python_version(), "platform": platform.platform(),
            "seconds": round(time.perf_counter() - t0, 1)}


def phase_screen(frames: list[FrameRef], cache: dict, workers: int, sfx: str) -> OcrOptions:
    t0 = time.perf_counter()
    kinds = ("none", "dim")
    rows = run(half_clips(frames, "_05"), SCREEN_OPTIONS, kinds, cache, workers, "screen")
    write_rows(f"stage7_fields_screen_{sfx}.csv", rows)
    by = {k: [r for r in rows if r["stress"] == k] for k in kinds}
    res: dict[str, dict] = {}
    for name in SCREEN_OPTIONS:
        e: dict = {"mean_cer": {k: round(mean_cer(by[k], name), 4) for k in kinds}}
        if name != "base":
            d = {k: paired_diff(by[k], name, "base") for k in kinds}
            e["vs_base"] = d
            e["passes"] = (d["none"]["ci95"][1] < 0.005
                           and float(np.mean([d[k]["mean_diff"] for k in kinds])) < 0
                           and any(d[k]["ci95"][1] < 0 for k in kinds))
        res[name] = e
    passed = [n for n, e in res.items() if e.get("passes")]
    scales = [n for n in passed if n.startswith("scale")]
    if len(scales) == 2:
        drop = max(scales, key=lambda n: float(np.mean(list(res[n]["mean_cer"].values()))))
        passed.remove(drop)
    combined = OcrOptions(name="combined")
    for n in passed:
        o = SCREEN_OPTIONS[n]
        combined = replace(combined, whitelist=combined.whitelist or o.whitelist,
                           psm13=combined.psm13 or o.psm13, nodict=combined.nodict or o.nodict,
                           scale=o.scale or combined.scale, border=combined.border or o.border,
                           ensemble=combined.ensemble or o.ensemble)
    out = {"phase": "screen", **meta(t0), "results": res, "passed": passed,
           "combined": asdict(combined),
           "settings": {k: by_setting(v, keys=("condition", "ftype")) for k, v in by.items()}}
    (RESULTS_DIR / f"stage7_summary_screen_{sfx}.json").write_text(json.dumps(out, indent=2),
                                                                   encoding="utf-8")
    (RESULTS_DIR / f"stage7_combined_{sfx}.json").write_text(json.dumps(asdict(combined), indent=2),
                                                             encoding="utf-8")
    print("\n[screen: frame 05]  real / dim     diff vs base: real [95% CI] | dim [95% CI]")
    for name, e in res.items():
        m = e["mean_cer"]
        line = f"  {name:10s} {m['none']:.3f} / {m['dim']:.3f}"
        if "vs_base" in e:
            d = e["vs_base"]
            line += (f"   {d['none']['mean_diff']:+.3f} [{d['none']['ci95'][0]:+.3f}, "
                     f"{d['none']['ci95'][1]:+.3f}] | {d['dim']['mean_diff']:+.3f} "
                     f"[{d['dim']['ci95'][0]:+.3f}, {d['dim']['ci95'][1]:+.3f}]  "
                     f"{'PASS' if e['passes'] else 'fail'}")
        print(line)
    print(f"\npassed: {passed} -> combined = {asdict(combined)}")
    return combined


def phase_confirm(frames: list[FrameRef], combined: OcrOptions, cache: dict, workers: int,
                  sfx: str) -> dict:
    t0 = time.perf_counter()
    opts = {"base": SCREEN_OPTIONS["base"], "combined": combined}
    ev = run([f for f in frames if f.name.endswith(("_15", "_25"))], opts, ("none",), cache,
             workers, "confirm: real (frames 15 + 25)")
    st = run(half_clips(frames, "_15"), opts, KINDS, cache, workers, "confirm: stress (frame 15)")
    rows = ev + st
    write_rows(f"stage7_fields_confirm_{sfx}.csv", rows)
    conds = ("none",) + KINDS
    by = {k: [r for r in rows if r["stress"] == k] for k in conds}
    m = {s: {k: round(mean_cer(by[k], s), 4) for k in conds} for s in opts}
    m4 = {s: round(float(np.mean(list(v.values()))), 4) for s, v in m.items()}
    d = {k: paired_diff(by[k], "combined", "base") for k in conds}
    dx = {k: paired_diff([{**r, "cer": r["exact"]} for r in by[k]], "combined", "base") for k in conds}
    adopt = d["none"]["ci95"][1] < 0.005 and m4["combined"] < m4["base"]
    final = asdict(combined) if adopt else asdict(SCREEN_OPTIONS["base"])
    out = {"phase": "confirm", **meta(t0), "combined": asdict(combined), "mean_cer": m,
           "mean_of_four": m4, "combined_vs_base": d, "exact_rate_combined_vs_base": dx,
           "adopt_combined": adopt, "final_ocr_options": final,
           "settings": {k: by_setting(v, keys=("condition", "ftype")) for k, v in by.items()}}
    (RESULTS_DIR / f"stage7_summary_confirm_{sfx}.json").write_text(json.dumps(out, indent=2),
                                                                    encoding="utf-8")
    print("\n[confirm] mean field CER  real / dim / shadow / both / mean")
    for s in opts:
        print(f"  {s:9s} {m[s]['none']:.3f} / {m[s]['dim']:.3f} / {m[s]['shadow']:.3f} / "
              f"{m[s]['both']:.3f} / {m4[s]:.3f}")
    print("combined - base: " + ", ".join(
        f"{k} {d[k]['mean_diff']:+.3f} [{d[k]['ci95'][0]:+.3f}, {d[k]['ci95'][1]:+.3f}]" for k in conds))
    print("exact-match rate, combined - base: " + ", ".join(
        f"{k} {dx[k]['mean_diff']:+.3f}" for k in conds))
    print(f"FINAL: adopt combined = {adopt}; OCR options = {final}")
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--phase", choices=("screen", "confirm", "all"), default="all")
    ap.add_argument("--types", nargs="*")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    ap.add_argument("--tag", default="")
    args = ap.parse_args(argv)
    print(f"tesseract {tesseract_version()}  python {platform.python_version()}  "
          f"opencv {cv2.__version__}")
    if LANG not in tesseract_langs():
        raise SystemExit(f"Tesseract language '{LANG}' is not installed")
    types = load_splits()["dev"]
    if args.types:
        bad = sorted(set(args.types) - set(types))
        if bad:
            ap.error(f"not in the dev split: {bad}")
        types = args.types
    frames = list_frames(types)
    if not frames:
        raise SystemExit("no frames found under data/raw/midv500")
    sfx = f"dev{'_' + args.tag if args.tag else ''}"
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    cache_path = RESULTS_DIR / "geometry_dev.json"
    cache = json.loads(cache_path.read_text(encoding="utf-8")) if cache_path.exists() else {}
    comb_path = RESULTS_DIR / f"stage7_combined_{sfx}.json"
    combined = None
    if args.phase in ("screen", "all"):
        combined = phase_screen(frames, cache, args.workers, sfx)
    if args.phase in ("confirm", "all"):
        if combined is None:
            if not comb_path.exists():
                raise SystemExit(f"{comb_path.name} missing: run --phase screen first")
            combined = OcrOptions(**json.loads(comb_path.read_text(encoding="utf-8")))
        if combined == OcrOptions():
            print("\nno option passed the screen: base stays; confirm phase skipped")
        else:
            phase_confirm(frames, combined, cache, args.workers, sfx)
    cache_path.write_text(json.dumps(dict(sorted(cache.items())), indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
