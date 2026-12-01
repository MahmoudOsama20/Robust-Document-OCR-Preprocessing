"""Stage 6: noise removal and the final thresholding decision.

Order of operations for every setting:  rectified colour card (Stage 3 geometry, cached)
-> [stress, if any] -> denoiser -> Stage 4 normalisation -> pipeline -> field crops -> OCR.

Pipelines
  color_div31     no thresholding (best non-binarized pipeline, Stage 4); the reference
  tess_lep_otsu   lum_div31 gray, Tesseract's Leptonica adaptive Otsu (thresholding_method=1)
  ag<w>           adaptive Gaussian threshold (C = 5, tuned in Stage 5) with window w
  ag<w>_despeckle the same, then black specks < 6 px removed

Phase A (select): frame 05 of the Stage 5 tuning half (175 frames), conditions real / dim /
dim + shadow. Pre-declared rules:
  * denoiser D* = lowest mean CER over the pipelines {color_div31, tess_lep_otsu, ag41} and the
    three conditions; adopted only if that mean is lower than with no denoising;
  * adaptive Gaussian window w* = lowest mean CER over the three conditions with D*;
  * despeckling is adopted for adaptive Gaussian if ag41_despeckle beats ag41 (no denoiser)
    on the same mean.
Phase B (final): frames 15 + 25 of all dev clips (real) and frame 15 of the tuning half under
dim / shadow / dim + shadow. Candidates tess_lep_otsu and the selected adaptive Gaussian, each
with no denoiser and with D*; reference color_div31 with the same denoiser. The rule declared
in docs/PROGRESS.md (Stage 5 decision) picks the final thresholding:
  qualify = paired CER difference to the reference has an upper 95% bound < +0.010 on real
            frames and in every stress condition;
  winner  = lowest mean of the four CERs among qualifying candidates; none -> no binarization.

Run:  uv run python scripts/stage6_denoise.py --phase all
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

os.environ.setdefault("OMP_THREAD_LIMIT", "1")

import cv2
import numpy as np

from docprep.binarize import binarize
from docprep.denoise import DENOISERS, denoise, despeckle
from docprep.evaluation import by_setting, paired_diff
from docprep.geometry import locate_document
from docprep.metrics import field_cer
from docprep.midv import FrameRef, list_frames, load_splits, load_template
from docprep.ocr import ocr_line, tesseract_langs, tesseract_version
from docprep.paths import RESULTS_DIR
from docprep.photometric import prepare_canvas
from docprep.rectify import crop_field, field_in_frame, field_on_canvas, rectify
from docprep.stress import KINDS, apply_stress

LANG = "eng"
AG_C = 5
AG_WINDOWS = (41, 61, 81)
MARGIN = 0.010
FIELD_COLS = ["setting", "stress", "doctype", "frame", "clip", "condition", "device", "field",
              "gt", "pred", "cer", "exact", "conf"]


def half_clips(frames: list[FrameRef], suffix: str) -> list[FrameRef]:
    """Same subset as Stage 5: one phone per document type, alternating A / S."""
    types = sorted({f.doctype for f in frames})
    phone = {dt: ("A" if i % 2 == 0 else "S") for i, dt in enumerate(types)}
    return [f for f in frames if f.name.endswith(suffix) and f.name[1] == phone[f.doctype]]


def crops_for(den: np.ndarray, pipeline: str, boxes: list) -> tuple[list, str]:
    """Field crops for a pipeline on a denoised colour canvas, and the Tesseract extra config."""
    if pipeline == "color_div31":
        c = prepare_canvas(den, "color_div31")
        return [crop_field(c, b) for b in boxes], ""
    gray = prepare_canvas(den, "lum_div31")
    if pipeline == "tess_lep_otsu":
        return [crop_field(gray, b) for b in boxes], "-c thresholding_method=1"
    if pipeline.startswith("ag"):
        w = int(pipeline[2:].split("_")[0])
        bw = binarize(gray, "adapt_gauss", {"w": w, "c": AG_C})
        if pipeline.endswith("_despeckle"):
            bw = despeckle(bw)
        return [crop_field(bw, b) for b in boxes], ""
    raise ValueError(pipeline)


def run_frame(ref: FrameRef, quad_entry: dict | None, settings: list[tuple[str, str]],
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
    boxes = [field_on_canvas(f, tpl) for f in fields]
    rows: list[dict] = []
    for kind in kinds:
        canvas = canvas0 if (canvas0 is None or kind == "none") else apply_stress(canvas0, kind, key)
        dens: dict[str, np.ndarray] = {}
        for pipeline, dname in settings:
            if canvas is None:
                crops, extra = [None] * len(fields), ""
            else:
                if dname not in dens:
                    dens[dname] = denoise(canvas, dname)
                crops, extra = crops_for(dens[dname], pipeline, boxes)
            for f, crop in zip(fields, crops):
                text, conf = (ocr_line(crop, psm=7, lang=LANG, extra=extra)
                              if crop is not None else ("", -1.0))
                c = field_cer(text, f.value)
                rows.append({**base, "setting": f"{pipeline}|{dname}", "stress": kind,
                             "field": f.name, "gt": f.value, "pred": text, "cer": round(c, 4),
                             "exact": int(c == 0.0), "conf": round(conf, 1)})
    return key, quad_entry, rows


def run(frames: list[FrameRef], settings: list[tuple[str, str]], kinds: tuple[str, ...],
        cache: dict, workers: int, label: str) -> list[dict]:
    print(f"\n== {label}: {len(frames)} frames x {len(kinds)} condition(s) x {len(settings)} settings")
    t0 = time.perf_counter()
    rows: list[dict] = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futs = [pool.submit(run_frame, f, cache.get(f"{f.doctype}/{f.name}"), settings, kinds)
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


def mean_cer(rows: list[dict], setting: str, kind: str) -> float:
    v = [float(r["cer"]) for r in rows if r["setting"] == setting and r["stress"] == kind]
    return float(np.mean(v)) if v else float("nan")


def meta(t0: float) -> dict:
    return {"tesseract": tesseract_version(), "opencv": cv2.__version__, "lang": LANG,
            "python": platform.python_version(), "platform": platform.platform(),
            "seconds": round(time.perf_counter() - t0, 1)}


def phase_select(frames: list[FrameRef], cache: dict, workers: int, sfx: str) -> dict:
    t0 = time.perf_counter()
    kinds = ("none", "dim", "both")
    pipelines = ["color_div31", "tess_lep_otsu"] + [f"ag{w}" for w in AG_WINDOWS]
    settings = [(p, d) for p in pipelines for d in DENOISERS] + [("ag41_despeckle", "none")]
    fr = half_clips(frames, "_05")
    rows = run(fr, settings, kinds, cache, workers, "select")
    write_rows(f"stage6_fields_select_{sfx}.csv", rows)
    table = {f"{p}|{d}": {k: round(mean_cer(rows, f"{p}|{d}", k), 4) for k in kinds}
             for p, d in settings}
    for v in table.values():
        v["mean"] = round(float(np.mean([v[k] for k in kinds])), 4)
    den_score = {d: round(float(np.mean([table[f"{p}|{d}"]["mean"]
                                         for p in ("color_div31", "tess_lep_otsu", "ag41")])), 4)
                 for d in DENOISERS}
    best_d = min(den_score, key=den_score.get)
    d_star = best_d if den_score[best_d] < den_score["none"] else "none"
    w_star = min(AG_WINDOWS, key=lambda w: table[f"ag{w}|{d_star}"]["mean"])
    use_despeckle = table["ag41_despeckle|none"]["mean"] < table["ag41|none"]["mean"]
    ag = f"ag{w_star}{'_despeckle' if use_despeckle else ''}"
    sel = {"denoiser": d_star, "denoiser_scores": den_score, "ag_window": w_star,
           "ag_despeckle": use_despeckle, "ag_pipeline": ag}
    out = {"phase": "select", "n_frames": len(fr), **meta(t0), "table": table, "selected": sel,
           "settings": {k: by_setting([r for r in rows if r["stress"] == k], keys=("condition",))
                        for k in kinds}}
    (RESULTS_DIR / f"stage6_summary_select_{sfx}.json").write_text(json.dumps(out, indent=2),
                                                                   encoding="utf-8")
    (RESULTS_DIR / f"stage6_selected_{sfx}.json").write_text(json.dumps(sel, indent=2),
                                                             encoding="utf-8")
    print("\n[select: frame 05] mean field CER   real / dim / both / mean")
    for name in sorted(table, key=lambda n: table[n]["mean"]):
        v = table[name]
        print(f"  {name:26s} {v['none']:.3f} / {v['dim']:.3f} / {v['both']:.3f} / {v['mean']:.3f}")
    print(f"\ndenoiser scores (mean over color_div31, tess_lep_otsu, ag41): {den_score}")
    print(f"selected: denoiser {d_star}; adaptive Gaussian {ag} (w {w_star})")
    return sel


def phase_final(frames: list[FrameRef], sel: dict, cache: dict, workers: int, sfx: str) -> dict:
    t0 = time.perf_counter()
    dens = ["none"] + ([sel["denoiser"]] if sel["denoiser"] != "none" else [])
    cands = ["tess_lep_otsu", sel["ag_pipeline"]]
    settings = [(p, d) for d in dens for p in ["color_div31"] + cands]
    ev = run([f for f in frames if f.name.endswith(("_15", "_25"))], settings, ("none",),
             cache, workers, "final: real (frames 15 + 25)")
    st = run(half_clips(frames, "_15"), settings, KINDS, cache, workers,
             "final: stress (frame 15)")
    rows = ev + st
    write_rows(f"stage6_fields_final_{sfx}.csv", rows)
    conds = ("none",) + KINDS
    by_cond = {k: [r for r in rows if r["stress"] == k] for k in conds}
    results: dict[str, dict] = {}
    for d in dens:
        ref = f"color_div31|{d}"
        for p in ["color_div31"] + cands:
            name = f"{p}|{d}"
            entry: dict = {"mean_cer": {k: round(mean_cer(by_cond[k], name, k), 4) for k in conds}}
            entry["mean_of_four"] = round(float(np.mean(list(entry["mean_cer"].values()))), 4)
            if p != "color_div31":
                entry["vs_reference"] = {k: paired_diff(by_cond[k], name, ref) for k in conds}
                entry["qualifies"] = all(entry["vs_reference"][k]["ci95"][1] < MARGIN for k in conds)
            results[name] = entry
    den_effect = ({k: paired_diff(by_cond[k], f"color_div31|{dens[1]}", "color_div31|none")
                   for k in conds} if len(dens) > 1 else {})
    qual = [n for n, e in results.items() if e.get("qualifies")]
    winner = min(qual, key=lambda n: results[n]["mean_of_four"]) if qual else None
    if winner is None:
        best_ref = min((f"color_div31|{d}" for d in dens), key=lambda n: results[n]["mean_of_four"])
        final = {"binarization": "none (Tesseract internal thresholding on the normalized image)",
                 "pipeline": best_ref}
    else:
        final = {"binarization": winner.split("|")[0], "pipeline": winner}
    out = {"phase": "final", "n_frames_real": len({(r['doctype'], r['frame']) for r in ev}),
           "n_frames_stress": len({(r['doctype'], r['frame']) for r in st}), **meta(t0),
           "selected": sel, "margin": MARGIN, "results": results,
           "denoiser_effect_on_reference": den_effect, "qualifying": qual, "final": final,
           "settings": {k: by_setting(v) for k, v in by_cond.items()}}
    (RESULTS_DIR / f"stage6_summary_final_{sfx}.json").write_text(
        json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    (RESULTS_DIR / f"stage6_decision_{sfx}.json").write_text(
        json.dumps({"selected": sel, "qualifying": qual, "final": final}, indent=2),
        encoding="utf-8")
    print("\n[final] mean field CER  real / dim / shadow / both / mean   "
          "(upper 95% bound of diff vs reference, real/dim/shadow/both)")
    for name, e in results.items():
        m = e["mean_cer"]
        line = (f"  {name:26s} {m['none']:.3f} / {m['dim']:.3f} / {m['shadow']:.3f} / "
                f"{m['both']:.3f} / {e['mean_of_four']:.3f}")
        if "vs_reference" in e:
            ups = "/".join(f"{e['vs_reference'][k]['ci95'][1]:+.3f}" for k in conds)
            line += f"   ({ups}) {'QUALIFIES' if e['qualifies'] else 'fails'}"
        print(line)
    print(f"\nFINAL: binarization = {final['binarization']}; pipeline = {final['pipeline']}")
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--phase", choices=("select", "final", "all"), default="all")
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
    sel_path = RESULTS_DIR / f"stage6_selected_{sfx}.json"
    sel = phase_select(frames, cache, args.workers, sfx) if args.phase in ("select", "all") else None
    if args.phase in ("final", "all"):
        if sel is None:
            if not sel_path.exists():
                raise SystemExit(f"{sel_path.name} missing: run --phase select first")
            sel = json.loads(sel_path.read_text(encoding="utf-8"))
        phase_final(frames, sel, cache, args.workers, sfx)
    cache_path.write_text(json.dumps(dict(sorted(cache.items())), indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
