"""Stage 5: binarization bake-off, scored field by field (goal-directed evaluation,
Trier & Jain 1995: a binarization is better if Tesseract reads more fields correctly).

Input: Stage 3 geometry (cached, results/geometry_dev.json) -> Stage 4 `lum_div31` gray card.

Phases (dev split; disjoint frames, so tuning never touches the frames that are scored):
  tune    frame 05 of half the dev clips (per document type, the clips of one phone,
          alternating between types, so all types / conditions / phones are covered).
          Every parameter setting in docprep.binarize.GRIDS.
          The lowest mean CER per method -> results/stage5_tuned_dev.json
  eval    frames 15 and 25 of every dev clip. Each method at its tuned setting, plus
            color_div31   best non-binarized pipeline (Stage 4 reference)
            tess_otsu     lum_div31 gray, Tesseract's default internal Otsu
            tess_lep_otsu / tess_sauvola   Tesseract's other internal modes (5.x)
  stress  frame 15 of the same half of the clips, degraded dim / shadow / both
          (docprep.stress), same settings as eval.
  all     tune, then eval, then stress.

Decision rule (fixed before running):
  1. Recommended binarization = lowest eval mean CER among the external methods and
     Tesseract's internal modes; if its paired difference to the runner-up has a CI that
     includes 0, the one with the lower mean stress CER (over the three conditions) wins.
  2. Binarization is *applied* in the pipeline only if the recommended method beats
     `color_div31` with a paired CI entirely below 0; otherwise the pipeline passes the
     normalized image to Tesseract (whose own thresholding then applies) and the
     recommended method is reported as the best choice when a binary image is required.

Run:  uv run python scripts/stage5_binarize.py --phase all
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

from docprep.binarize import (CANVAS_METHODS, GRIDS, TESSERACT_MODES, binarize, config_name,
                              otsu)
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
FIELD_COLS = ["setting", "stress", "doctype", "frame", "clip", "condition", "device", "field",
              "gt", "pred", "cer", "exact", "conf"]
# setting spec: (name, kind, method, params); kind in {"ref", "tess", "ext"}
Spec = tuple[str, str, str, dict]


def tune_specs() -> list[Spec]:
    return [(config_name(m, p), "ext", m, p) for m, grid in GRIDS.items() for p in grid]


def eval_specs(tuned: dict[str, dict]) -> list[Spec]:
    specs: list[Spec] = [("color_div31", "ref", "", {})]
    specs += [(name, "tess", name, {"thresholding_method": mode})
              for name, mode in TESSERACT_MODES.items()]
    specs += [(m, "ext", m, tuned[m]["params"]) for m in GRIDS]
    return specs


def half_clips(frames: list[FrameRef], suffix: str) -> list[FrameRef]:
    """Frames ending in `suffix` from one phone per document type, alternating A / S."""
    types = sorted({f.doctype for f in frames})
    phone = {dt: ("A" if i % 2 == 0 else "S") for i, dt in enumerate(types)}
    return [f for f in frames if f.name.endswith(suffix) and f.name[1] == phone[f.doctype]]


def run_frame(ref: FrameRef, quad_entry: dict | None, specs: list[Spec],
              kinds: tuple[str, ...]) -> tuple[str, dict, list[dict], dict[str, float]]:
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
    ms: dict[str, float] = {}
    for kind in kinds:
        canvas = canvas0 if (canvas0 is None or kind == "none") else apply_stress(canvas0, kind, key)
        gray = prepare_canvas(canvas, "lum_div31") if canvas is not None else None
        for name, sk, method, params in specs:
            t = time.perf_counter()
            extra = ""
            if canvas is None:
                crops = [None] * len(fields)
            elif sk == "ref":
                cc = prepare_canvas(canvas, "color_div31")
                crops = [crop_field(cc, b) for b in boxes]
            elif sk == "tess":
                crops = [crop_field(gray, b) for b in boxes]
                extra = f"-c thresholding_method={params['thresholding_method']}"
            elif method in CANVAS_METHODS:
                bw = binarize(gray, method, params)
                crops = [crop_field(bw, b) for b in boxes]
            else:                                   # otsu: global within the field
                crops = [otsu(crop_field(gray, b)) for b in boxes]
            ms[f"{kind}:{name}"] = (time.perf_counter() - t) * 1000
            for f, crop in zip(fields, crops):
                text, conf = (ocr_line(crop, psm=7, lang=LANG, extra=extra)
                              if crop is not None else ("", -1.0))
                c = field_cer(text, f.value)
                rows.append({**base, "setting": name, "stress": kind, "field": f.name,
                             "gt": f.value, "pred": text, "cer": round(c, 4),
                             "exact": int(c == 0.0), "conf": round(conf, 1)})
    return key, quad_entry, rows, ms


def run_phase(phase: str, frames: list[FrameRef], specs: list[Spec], kinds: tuple[str, ...],
              cache: dict, workers: int) -> tuple[list[dict], dict[str, float]]:
    print(f"\n== {phase}: {len(frames)} frames x {len(kinds)} condition(s) x {len(specs)} settings")
    t0 = time.perf_counter()
    rows: list[dict] = []
    ms: dict[str, list[float]] = {}
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futs = [pool.submit(run_frame, f, cache.get(f"{f.doctype}/{f.name}"), specs, kinds)
                for f in frames]
        for i, fut in enumerate(as_completed(futs), 1):
            key, entry, r, m = fut.result()
            cache.setdefault(key, entry)
            rows.extend(r)
            for k, v in m.items():
                ms.setdefault(k, []).append(v)
            if i % 25 == 0 or i == len(frames):
                el = time.perf_counter() - t0
                print(f"  {i}/{len(frames)} frames  {el:.0f} s  "
                      f"(~{el / i * (len(frames) - i):.0f} s left)", flush=True)
    rows.sort(key=lambda r: (r["stress"], r["setting"], r["doctype"], r["frame"], r["field"]))
    return rows, {k: round(float(np.mean(v)), 2) for k, v in sorted(ms.items())}


def write_rows(name: str, rows: list[dict]) -> None:
    with (RESULTS_DIR / name).open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=FIELD_COLS)
        w.writeheader()
        w.writerows(rows)


def meta(t0: float) -> dict:
    return {"tesseract": tesseract_version(), "opencv": cv2.__version__, "lang": LANG,
            "python": platform.python_version(), "platform": platform.platform(),
            "seconds": round(time.perf_counter() - t0, 1)}


def phase_tune(frames: list[FrameRef], cache: dict, workers: int, sfx: str) -> dict:
    t0 = time.perf_counter()
    fr = half_clips(frames, "_05")
    rows, ms = run_phase("tune", fr, tune_specs(), ("none",), cache, workers)
    write_rows(f"stage5_fields_tune_{sfx}.csv", rows)
    summ = by_setting(rows, keys=("condition",))
    tuned: dict[str, dict] = {}
    for m, grid in GRIDS.items():
        scored = [(summ[config_name(m, p)]["overall"]["mean_cer"], p) for p in grid]
        cer, p = min(scored, key=lambda x: x[0])
        edge = [k for k in p if len({q[k] for q in grid}) > 1
                and p[k] in (min(q[k] for q in grid), max(q[k] for q in grid))]
        tuned[m] = {"params": p, "tune_cer": cer, "at_grid_edge": edge,
                    "grid": [{"params": q, "mean_cer": c} for c, q in scored]}
    out = {"phase": "tune", "n_frames": len(fr), **meta(t0), "tuned": tuned,
           "settings": summ, "binarize_ms_mean": ms}
    (RESULTS_DIR / f"stage5_summary_tune_{sfx}.json").write_text(json.dumps(out, indent=2),
                                                                 encoding="utf-8")
    (RESULTS_DIR / f"stage5_tuned_{sfx}.json").write_text(
        json.dumps({m: {"params": v["params"], "tune_cer": v["tune_cer"],
                        "at_grid_edge": v["at_grid_edge"]} for m, v in tuned.items()},
                   indent=2), encoding="utf-8")
    print("\ntuned (frame 05):")
    for m, v in tuned.items():
        edge = f"  (on grid edge: {', '.join(v['at_grid_edge'])})" if v["at_grid_edge"] else ""
        print(f"  {m:12s} {v['params']}  CER {v['tune_cer']:.3f}{edge}")
    return tuned


def phase_eval(frames: list[FrameRef], tuned: dict, cache: dict, workers: int, sfx: str,
               stress_summary: dict | None) -> dict:
    t0 = time.perf_counter()
    fr = [f for f in frames if f.name.endswith(("_15", "_25"))]
    specs = eval_specs(tuned)
    rows, ms = run_phase("eval", fr, specs, ("none",), cache, workers)
    write_rows(f"stage5_fields_eval_{sfx}.csv", rows)
    summ = by_setting(rows)
    names = [s[0] for s in specs]
    vs_ref = {n: paired_diff(rows, n, "color_div31") for n in names if n != "color_div31"}
    binarizers = sorted((n for n in names if n != "color_div31"),
                        key=lambda n: summ[n]["overall"]["mean_cer"])
    out = {"phase": "eval", "n_frames": len(fr), **meta(t0), "tuned": tuned,
           "ranking": binarizers, "paired_vs_color_div31": vs_ref,
           "paired_best_vs_runner_up": paired_diff(rows, binarizers[0], binarizers[1]),
           "settings": summ, "binarize_ms_mean": ms}
    (RESULTS_DIR / f"stage5_summary_eval_{sfx}.json").write_text(
        json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print("\n[eval: frames 15 + 25] mean field CER [95% CI]  exact   diff vs color_div31 [95% CI]")
    for n in ["color_div31"] + binarizers:
        o = summ[n]["overall"]
        d = vs_ref.get(n)
        dt = f"{d['mean_diff']:+.3f} [{d['ci95'][0]:+.3f}, {d['ci95'][1]:+.3f}]" if d else "   (reference)"
        print(f"  {n:14s} {o['mean_cer']:.3f} [{o['cer_ci95'][0]:.3f}, {o['cer_ci95'][1]:.3f}]"
              f"  {o['exact_rate']:5.1%}   {dt}")
    return out


def phase_stress(frames: list[FrameRef], tuned: dict, cache: dict, workers: int, sfx: str) -> dict:
    t0 = time.perf_counter()
    fr = half_clips(frames, "_15")
    specs = eval_specs(tuned)
    rows, ms = run_phase("stress", fr, specs, KINDS, cache, workers)
    write_rows(f"stage5_fields_stress_{sfx}.csv", rows)
    per_kind = {k: {"settings": by_setting([r for r in rows if r["stress"] == k], keys=("condition",)),
                    "paired_vs_color_div31": {s[0]: paired_diff([r for r in rows if r["stress"] == k],
                                                                s[0], "color_div31")
                                              for s in specs if s[0] != "color_div31"}}
                for k in KINDS}
    mean_stress = {s[0]: round(float(np.mean([per_kind[k]["settings"][s[0]]["overall"]["mean_cer"]
                                              for k in KINDS])), 4) for s in specs}
    out = {"phase": "stress", "n_frames": len(fr), **meta(t0), "tuned": tuned,
           "results": per_kind, "mean_cer_over_conditions": mean_stress, "binarize_ms_mean": ms}
    (RESULTS_DIR / f"stage5_summary_stress_{sfx}.json").write_text(
        json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print("\n[stress: frame 15] mean field CER   dim / shadow / both / mean")
    for s in sorted(mean_stress, key=mean_stress.get):
        v = [per_kind[k]["settings"][s]["overall"]["mean_cer"] for k in KINDS]
        print(f"  {s:14s} {v[0]:.3f} / {v[1]:.3f} / {v[2]:.3f} / {mean_stress[s]:.3f}")
    return out


def decide(ev: dict, st: dict, sfx: str) -> dict:
    rank = ev["ranking"]
    best, runner = rank[0], rank[1]
    pr = ev["paired_best_vs_runner_up"]
    tie = pr["ci95"][0] <= 0 <= pr["ci95"][1]
    chosen = best
    if tie:
        ms = st["mean_cer_over_conditions"]
        chosen = min((best, runner), key=lambda n: ms[n])
    d_ref = ev["paired_vs_color_div31"][chosen]
    apply_it = d_ref["ci95"][1] < 0
    dec = {"recommended_binarization": chosen, "eval_best": best, "runner_up": runner,
           "best_vs_runner_up": pr, "tie_broken_by_stress": tie,
           "recommended_vs_color_div31": d_ref,
           "apply_binarization_in_pipeline": apply_it,
           "pipeline_output": chosen if apply_it else "color_div31 (no external binarization)"}
    (RESULTS_DIR / f"stage5_decision_{sfx}.json").write_text(json.dumps(dec, indent=2),
                                                            encoding="utf-8")
    print(f"\ndecision: recommended binarization = {chosen}"
          f"{' (tie broken by stress)' if tie else ''}; "
          f"apply in pipeline: {apply_it}  (vs color_div31 {d_ref['mean_diff']:+.3f} "
          f"[{d_ref['ci95'][0]:+.3f}, {d_ref['ci95'][1]:+.3f}])")
    return dec


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--phase", choices=("tune", "eval", "stress", "all"), default="all")
    ap.add_argument("--split", choices=("dev",), default="dev",
                    help="Stage 5 runs on dev only; the test split is used once in Stage 8")
    ap.add_argument("--types", nargs="*")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    ap.add_argument("--tag", default="")
    args = ap.parse_args(argv)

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
    if not frames:
        raise SystemExit("no frames found under data/raw/midv500")
    sfx = f"{args.split}{'_' + args.tag if args.tag else ''}"
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    cache_path = RESULTS_DIR / f"geometry_{args.split}.json"
    cache = json.loads(cache_path.read_text(encoding="utf-8")) if cache_path.exists() else {}
    tuned_path = RESULTS_DIR / f"stage5_tuned_{sfx}.json"

    tuned = None
    if args.phase in ("tune", "all"):
        tuned = phase_tune(frames, cache, args.workers, sfx)
    if tuned is None:
        if not tuned_path.exists():
            raise SystemExit(f"{tuned_path.name} missing: run --phase tune first")
        tuned = json.loads(tuned_path.read_text(encoding="utf-8"))
    ev = st = None
    if args.phase in ("eval", "all"):
        ev = phase_eval(frames, tuned, cache, args.workers, sfx, None)
    if args.phase in ("stress", "all"):
        st = phase_stress(frames, tuned, cache, args.workers, sfx)
    cache_path.write_text(json.dumps(dict(sorted(cache.items())), indent=1), encoding="utf-8")
    ev_path = RESULTS_DIR / f"stage5_summary_eval_{sfx}.json"
    st_path = RESULTS_DIR / f"stage5_summary_stress_{sfx}.json"
    if ev is None and ev_path.exists():
        ev = json.loads(ev_path.read_text(encoding="utf-8"))
    if st is None and st_path.exists():
        st = json.loads(st_path.read_text(encoding="utf-8"))
    if ev is not None and st is not None:
        decide(ev, st, sfx)
    return 0


if __name__ == "__main__":
    sys.exit(main())
