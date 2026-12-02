"""Stage 8: the one-time final test of the frozen pipeline on the held-out test split.

Everything was decided on the 35 dev document types (Stages 2-7). Here the frozen pipeline is
run once on the 14 test types, which no earlier stage looked at.

Sets
  midv500   all 30 test frames per document type (10 clips x 3 frames), 420 frames
  stress    frame 15 of every test clip, degraded dim / shadow / dim + shadow after
            rectification (as in Stages 4-7)
  midv2019  the test types in MIDV-2019 (real low light and strong distortion, 2160 x 3840),
            if data/raw/midv2019 is present

Settings (each field read on its own unless stated)
  raw_full        Tesseract --psm 3 on the whole raw photo; a field counts by its best-matching
                  substring of the page text. The "before" of the brief.
  oracle_base     annotated corners, 300 DPI, colour crop, --psm 7 (Stage 2 reference)
  final           frozen pipeline: locate (Stage 3) -> noise-gated bilateral (6b) -> division
                  per colour channel (4) -> --psm 13 colour / Leptonica confidence ensemble (7)
  Ablations: final with one part changed
  abl_stage1_geometry   Stage 1 corners only (no refinement, no keypoints, no orientation)
  abl_oracle_geometry   annotated corners instead of located ones (geometry upper bound)
  abl_no_gate           never denoise
  abl_no_division       no background division
  abl_base_reading      --psm 7 colour crop only (no ensemble, no psm 13)
  abl_no_preproc        located card, no denoising, no division, --psm 7 (Stage 3 output)

The test split is used once: the script refuses to run if results/stage8_summary_test.json
exists, unless --force is given (which must then be reported).

Run:  uv run python scripts/stage8_final_test.py --final-test-run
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

from docprep.denoise import denoise, estimate_noise
from docprep.evaluation import by_setting, paired_diff
from docprep.fieldocr import FINAL_OPTIONS, OcrOptions, field_type, read_field
from docprep.geometry import locate_document, sharpness
from docprep.localize import localize
from docprep.metrics import best_substring_distance, field_cer, normalize
from docprep.midv import MIDV500_DIR, MIDV2019_DIR, FrameRef, list_frames, load_splits, load_template
from docprep.ocr import ocr, tesseract_langs, tesseract_version
from docprep.paths import RESULTS_DIR
from docprep.photometric import prepare_canvas
from docprep.pipeline import DENOISER, NOISE_THRESHOLD, Prepared, preprocess_canvas
from docprep.rectify import field_in_frame, field_on_canvas, rectify
from docprep.stress import KINDS, apply_stress

LANG = "eng"
BLUR_THRESHOLD = 70.5           # Stage 3, variance of Laplacian on the 300 DPI card
BASE = OcrOptions(name="base")
FIELD_COLS = ["set", "setting", "stress", "doctype", "frame", "clip", "condition", "device",
              "field", "ftype", "gt", "pred", "cer", "exact", "conf", "source"]
FRAME_COLS = ["set", "stress", "doctype", "frame", "clip", "condition", "device", "n_fields",
              "located", "loc_source", "noise_sigma", "denoised", "sharpness", "blur_reject",
              "t_locate", "t_preprocess", "t_read", "t_total"]


def prep_variant(canvas: np.ndarray, *, gate: bool = True, division: bool = True) -> Prepared:
    if gate and division:
        return preprocess_canvas(canvas)
    sigma = estimate_noise(cv2.cvtColor(canvas, cv2.COLOR_BGR2GRAY))
    noisy = gate and sigma > NOISE_THRESHOLD
    den = denoise(canvas, DENOISER) if noisy else canvas
    if division:
        return Prepared(prepare_canvas(den, "color_div31"), prepare_canvas(den, "lum_div31"),
                        sigma, noisy)
    return Prepared(den, cv2.cvtColor(den, cv2.COLOR_BGR2GRAY), sigma, noisy)


def run_frame(ref: FrameRef, set_name: str, kinds: tuple[str, ...],
              settings: tuple[str, ...]) -> tuple[list[dict], list[dict], dict]:
    tpl = load_template(ref.doctype)
    img = ref.image()
    gt = ref.quad()
    fields = [f for f in tpl.fields if f.latin and field_in_frame(f, tpl, gt, img.shape)]
    base = {"set": set_name, "doctype": ref.doctype, "frame": ref.name, "clip": ref.clip,
            "condition": ref.condition, "device": ref.device}
    rows: list[dict] = []
    frames: list[dict] = []

    t0 = time.perf_counter()
    loc = locate_document(img, tpl)
    t_locate = time.perf_counter() - t0
    canvas_loc = rectify(img, loc.quad, tpl) if loc is not None else None
    canvas_gt = rectify(img, gt, tpl)
    canvas_s1 = None
    if "abl_stage1_geometry" in settings:
        s1 = localize(img)
        canvas_s1 = rectify(img, s1.quad, tpl) if s1 is not None else None
    page = normalize(ocr(img, psm=3, lang=LANG)) if "raw_full" in settings else ""
    entry = {"quad": loc.quad.round(3).tolist() if loc is not None else None,
             "source": loc.source if loc is not None else "none"}

    def add(setting: str, kind: str, results: list[tuple[str, float, str]]) -> None:
        for f, (text, conf, src) in zip(fields, results):
            c = field_cer(text, f.value)
            rows.append({**base, "setting": setting, "stress": kind, "field": f.name,
                         "ftype": field_type(f.value), "gt": f.value, "pred": text,
                         "cer": round(c, 4), "exact": int(c == 0.0), "conf": round(conf, 1),
                         "source": src})

    def read_all(prep: Prepared | None, opts: OcrOptions) -> list[tuple[str, float, str]]:
        if prep is None:
            return [("", -1.0, "none")] * len(fields)
        return [read_field(prep.color, prep.gray, field_on_canvas(f, tpl), field_type(f.value),
                           opts, LANG) for f in fields]

    for kind in kinds:
        def stressed(c: np.ndarray | None) -> np.ndarray | None:
            if c is None or kind == "none":
                return c
            return apply_stress(c, kind, f"{ref.doctype}/{ref.name}")

        cl, cg, c1 = stressed(canvas_loc), stressed(canvas_gt), stressed(canvas_s1)
        t1 = time.perf_counter()
        prep_final = preprocess_canvas(cl) if cl is not None else None
        t_pre = time.perf_counter() - t1
        t2 = time.perf_counter()
        final_res = read_all(prep_final, FINAL_OPTIONS)
        t_read = time.perf_counter() - t2
        add("final", kind, final_res)
        for s in settings:
            if s == "raw_full" and kind == "none":
                for f in fields:
                    target = normalize(f.value)
                    d = best_substring_distance(target, page)
                    c = min(1.0, d / max(len(target), 1))
                    rows.append({**base, "setting": s, "stress": kind, "field": f.name,
                                 "ftype": field_type(f.value), "gt": f.value, "pred": "",
                                 "cer": round(c, 4), "exact": int(c == 0.0), "conf": -1.0,
                                 "source": "page"})
            elif s == "oracle_base":
                add(s, kind, read_all(Prepared(cg, cv2.cvtColor(cg, cv2.COLOR_BGR2GRAY), 0, False), BASE))
            elif s == "abl_oracle_geometry":
                add(s, kind, read_all(preprocess_canvas(cg), FINAL_OPTIONS))
            elif s == "abl_stage1_geometry":
                add(s, kind, read_all(preprocess_canvas(c1) if c1 is not None else None, FINAL_OPTIONS))
            elif s == "abl_no_gate":
                if prep_final is not None and not prep_final.denoised:
                    add(s, kind, final_res)                 # identical when the gate is closed
                else:
                    add(s, kind, read_all(prep_variant(cl, gate=False) if cl is not None else None,
                                          FINAL_OPTIONS))
            elif s == "abl_no_division":
                add(s, kind, read_all(prep_variant(cl, division=False) if cl is not None else None,
                                      FINAL_OPTIONS))
            elif s == "abl_base_reading":
                add(s, kind, read_all(prep_final, BASE))
            elif s == "abl_no_preproc":
                add(s, kind, read_all(prep_variant(cl, gate=False, division=False)
                                      if cl is not None else None, BASE))
        sh = sharpness(cv2.cvtColor(cl, cv2.COLOR_BGR2GRAY)) if cl is not None else float("nan")
        frames.append({**base, "stress": kind, "n_fields": len(fields), "located": int(cl is not None),
                       "loc_source": entry["source"],
                       "noise_sigma": round(prep_final.noise_sigma, 3) if prep_final else "",
                       "denoised": int(prep_final.denoised) if prep_final else "",
                       "sharpness": round(sh, 2) if cl is not None else "",
                       "blur_reject": int(sh < BLUR_THRESHOLD) if cl is not None else "",
                       "t_locate": round(t_locate, 3), "t_preprocess": round(t_pre, 3),
                       "t_read": round(t_read, 3),
                       "t_total": round(t_locate + t_pre + t_read, 3)})
    return rows, frames, {f"{ref.doctype}/{ref.name}": entry}


def run(frames: list[FrameRef], set_name: str, kinds: tuple[str, ...], settings: tuple[str, ...],
        workers: int) -> tuple[list[dict], list[dict], dict]:
    print(f"\n== {set_name}: {len(frames)} frames x {len(kinds)} condition(s) x "
          f"{len(settings) + 1} settings")
    t0 = time.perf_counter()
    rows: list[dict] = []
    fr_rows: list[dict] = []
    geo: dict = {}
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futs = [pool.submit(run_frame, f, set_name, kinds, settings) for f in frames]
        for i, fut in enumerate(as_completed(futs), 1):
            r, fr, g = fut.result()
            rows += r
            fr_rows += fr
            geo.update(g)
            if i % 25 == 0 or i == len(frames):
                el = time.perf_counter() - t0
                print(f"  {i}/{len(frames)} frames  {el:.0f} s  "
                      f"(~{el / i * (len(frames) - i):.0f} s left)", flush=True)
    return rows, fr_rows, geo


def summarise(rows: list[dict], frames: list[dict], kinds: tuple[str, ...],
              comparisons: list[tuple[str, str]]) -> dict:
    out: dict = {}
    for k in kinds:
        rk = [r for r in rows if r["stress"] == k]
        fk = [f for f in frames if f["stress"] == k]
        if not rk:
            continue
        settings = sorted({r["setting"] for r in rk})
        pairs = {f"{a} - {b}": paired_diff(rk, a, b) for a, b in comparisons
                 if a in settings and b in settings}
        exact = {f"{a} - {b}": paired_diff([{**r, "cer": r["exact"]} for r in rk], a, b)
                 for a, b in comparisons if a in settings and b in settings}
        located = [f for f in fk if f["located"] == 1]
        kept = {(f["doctype"], f["frame"]) for f in located if f["blur_reject"] == 0}
        fin = [r for r in rk if r["setting"] == "final"]
        out[k] = {
            "settings": by_setting(rk, keys=("condition", "device", "doctype", "ftype")),
            "paired_cer": pairs, "paired_exact": exact,
            "n_frames": len(fk), "located_rate": round(len(located) / max(len(fk), 1), 4),
            "gate_fired_rate": round(float(np.mean([f["denoised"] == 1 for f in located])), 4)
            if located else None,
            "blur_gate": {
                "threshold": BLUR_THRESHOLD,
                "reject_rate": round(float(np.mean([f["blur_reject"] == 1 for f in located])), 4)
                if located else None,
                "final_cer_kept": round(float(np.mean([float(r["cer"]) for r in fin
                                                       if (r["doctype"], r["frame"]) in kept])), 4)
                if kept else None,
                "final_cer_rejected": round(float(np.mean([float(r["cer"]) for r in fin
                                                           if (r["doctype"], r["frame"]) not in kept])), 4)
                if len(kept) < len(fk) else None},
            "time_s_mean": {t: round(float(np.mean([f[t] for f in fk])), 3)
                            for t in ("t_locate", "t_preprocess", "t_read", "t_total")},
        }
    return out


def write_csv(path: Path, cols: list[str], rows: list[dict]) -> None:
    with path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)


def print_set(name: str, s: dict) -> None:
    for k, v in s.items():
        print(f"\n[{name} / {k}] mean field CER [95% CI]  exact   "
              f"(located {v['located_rate']:.0%}, gate fired {v['gate_fired_rate']})")
        for setting, d in sorted(v["settings"].items(), key=lambda x: x[1]["overall"]["mean_cer"]):
            o = d["overall"]
            print(f"  {setting:20s} {o['mean_cer']:.3f} [{o['cer_ci95'][0]:.3f}, "
                  f"{o['cer_ci95'][1]:.3f}]  {o['exact_rate']:5.1%}")
        for label, p in v["paired_cer"].items():
            print(f"    {label:34s} {p['mean_diff']:+.3f} [{p['ci95'][0]:+.3f}, {p['ci95'][1]:+.3f}]")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--final-test-run", action="store_true", required=True)
    ap.add_argument("--force", action="store_true", help="re-run although results exist")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    ap.add_argument("--types", nargs="*", help="(debug) subset of test types")
    ap.add_argument("--split", default="test", choices=("test", "dev"),
                    help="(debug only) dev for a dry run of the script")
    args = ap.parse_args(argv)
    sfx = args.split + ("_subset" if args.types else "")
    summary_path = RESULTS_DIR / f"stage8_summary_{sfx}.json"
    if summary_path.exists() and not args.force:
        raise SystemExit(f"{summary_path.name} exists: the test split is evaluated once. "
                         "Use --force only for a documented re-run.")
    print(f"tesseract {tesseract_version()}  python {platform.python_version()}  "
          f"opencv {cv2.__version__}")
    if LANG not in tesseract_langs():
        raise SystemExit(f"Tesseract language '{LANG}' is not installed")
    types = args.types or load_splits()[args.split]
    t0 = time.perf_counter()
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    all_main = ("raw_full", "oracle_base", "abl_stage1_geometry", "abl_oracle_geometry",
                "abl_no_gate", "abl_no_division", "abl_base_reading", "abl_no_preproc")
    comps = [("final", "raw_full"), ("final", "oracle_base"), ("final", "abl_no_preproc"),
             ("abl_stage1_geometry", "final"), ("abl_oracle_geometry", "final"),
             ("abl_no_gate", "final"), ("abl_no_division", "final"), ("abl_base_reading", "final")]
    summary: dict = {"split": args.split, "doctypes": types, "forced_rerun": bool(args.force),
                     "tesseract": tesseract_version(), "opencv": cv2.__version__, "lang": LANG,
                     "python": platform.python_version(), "platform": platform.platform(),
                     "frozen": {"noise_threshold": NOISE_THRESHOLD, "denoiser": DENOISER,
                                "ocr": FINAL_OPTIONS.__dict__, "blur_threshold": BLUR_THRESHOLD},
                     "sets": {}}
    geometry: dict = {}

    frames = list_frames(types, MIDV500_DIR)
    rows, fr, geo = run(frames, "midv500", ("none",), all_main, args.workers)
    geometry.update(geo)
    stress_frames = [f for f in frames if f.name.endswith("_15")]
    st_settings = ("abl_no_gate", "abl_no_division", "abl_base_reading", "abl_no_preproc")
    rs, fs, _ = run(stress_frames, "stress", KINDS, st_settings, args.workers)
    m19 = list_frames(types, MIDV2019_DIR) if MIDV2019_DIR.exists() else []
    r19: list[dict] = []
    f19: list[dict] = []
    if m19:
        r19, f19, g19 = run(m19, "midv2019", ("none",),
                            ("raw_full", "oracle_base", "abl_stage1_geometry", "abl_no_gate",
                             "abl_no_division", "abl_base_reading", "abl_no_preproc"), args.workers)
        geometry.update({f"midv2019/{k}": v for k, v in g19.items()})
    else:
        print("\nno data/raw/midv2019: MIDV-2019 set skipped")

    for name, r, f in (("midv500", rows, fr), ("stress", rs, fs), ("midv2019", r19, f19)):
        if not r:
            continue
        r.sort(key=lambda x: (x["stress"], x["setting"], x["doctype"], x["frame"], x["field"]))
        write_csv(RESULTS_DIR / f"stage8_fields_{name}_{sfx}.csv", FIELD_COLS, r)
        write_csv(RESULTS_DIR / f"stage8_frames_{name}_{sfx}.csv", FRAME_COLS, f)
        kinds = KINDS if name == "stress" else ("none",)
        summary["sets"][name] = summarise(r, f, kinds, comps)
        if name == "midv2019":                         # low light and distortion separately
            for cond in ("low_light", "distorted"):
                rc = [x for x in r if x["condition"] == cond]
                fc = [x for x in f if x["condition"] == cond]
                if rc:
                    summary["sets"][f"midv2019_{cond}"] = summarise(rc, fc, ("none",), comps)
    summary["seconds"] = round(time.perf_counter() - t0, 1)
    (RESULTS_DIR / f"geometry_{sfx}.json").write_text(json.dumps(dict(sorted(geometry.items())),
                                                                indent=1), encoding="utf-8")
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    for name, s in summary["sets"].items():
        print_set(name, s)
    print(f"\nwrote results/stage8_*_{sfx}.* in {summary['seconds']:.0f} s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
