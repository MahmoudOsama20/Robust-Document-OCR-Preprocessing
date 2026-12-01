"""Stage 3: geometry. Corner refinement, keypoint localization, orientation, template
registration and a blur gate, scored field by field on the dev split.

Settings (each field read on its own, --psm 7, colour, 300 DPI canvas):
  oracle_color     annotated corners (upper reference, as in Stage 2)
  detected_color   Stage 1 corners as-is (Stage 2 reference)
  s3_edge          Stage 1 corners -> edge-line refinement -> orientation by template
  s3_kp            SIFT keypoints matched to the template's static design -> homography
  s3_best          per frame, whichever of s3_edge / s3_kp agrees better with the template
  s3_best_ecc      s3_best + ECC registration to the template (accepted only if it helps)

Writes results/stage3_fields_<split>.csv, results/stage3_frames_<split>.csv and
results/stage3_summary_<split>.json.

Run (dev):  uv run python scripts/stage3_geometry.py
Quick try:  uv run python scripts/stage3_geometry.py --types 01_alb_id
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

from docprep.evaluation import auc, by_setting, paired_diff
from docprep.geometry import (apply_registration, locate_by_keypoints, orient_by_template,
                              refine_corners, register_to_template, sharpness, verify)
from docprep.localize import localize, order_quad
from docprep.metrics import field_cer
from docprep.midv import FrameRef, list_frames, load_splits, load_template
from docprep.ocr import ocr_line, osd_rotation, tesseract_langs, tesseract_version
from docprep.paths import RESULTS_DIR
from docprep.rectify import crop_field, field_in_frame, field_on_canvas, rectify

LANG = "eng"
SETTINGS = ("oracle_color", "detected_color", "s3_edge", "s3_kp", "s3_best", "s3_best_ecc")
UNREADABLE_CER = 0.75          # a frame counts as unreadable if its mean field CER >= this
GATE_PRECISION = 0.75          # pre-declared rule for picking the blur threshold on dev
FIELD_COLS = ["setting", "doctype", "frame", "clip", "condition", "device", "field",
              "gt", "pred", "cer", "exact", "conf"]
FRAME_COLS = ["doctype", "frame", "clip", "condition", "device", "n_fields",
              "err_detected", "err_edge", "err_kp", "err_best", "v_edge", "v_kp", "best_from",
              "kp_inliers", "orient_template_ok", "orient_osd", "ecc_accepted", "ecc_ncc_before",
              "ecc_ncc_after", "sharp_lapvar", "sharp_norm", "frame_cer_best_ecc",
              "t_localize", "t_refine_orient", "t_keypoints", "t_ecc", "seconds"]


def doc_corner_error(quad: np.ndarray | None, gt: np.ndarray) -> float | str:
    """Mean corner distance in document order (orientation errors count as errors)."""
    if quad is None:
        return ""
    return round(float(np.mean(np.linalg.norm(np.asarray(quad) - gt, axis=1))), 2)


def correct_shift(quad_img_order: np.ndarray, gt: np.ndarray) -> int:
    q = order_quad(quad_img_order)
    errs = [np.mean(np.linalg.norm(np.roll(q, -k, axis=0) - gt, axis=1)) for k in range(4)]
    return int(np.argmin(errs))


def run_frame(ref: FrameRef, use_osd: bool) -> tuple[dict, list[dict]]:
    t0 = time.perf_counter()
    tpl = load_template(ref.doctype)
    img = ref.image()
    gt = ref.quad()
    fields = [f for f in tpl.fields if f.latin and field_in_frame(f, tpl, gt, img.shape)]
    base = {"doctype": ref.doctype, "frame": ref.name, "clip": ref.clip,
            "condition": ref.condition, "device": ref.device}
    fr: dict = {**base, "n_fields": len(fields)}
    rows: list[dict] = []

    def read(setting: str, canvas: np.ndarray | None) -> list[dict]:
        out = []
        for f in fields:
            if canvas is None:
                text, conf = "", -1.0
            else:
                text, conf = ocr_line(crop_field(canvas, field_on_canvas(f, tpl)), psm=7, lang=LANG)
            c = field_cer(text, f.value)
            out.append({**base, "setting": setting, "field": f.name, "gt": f.value, "pred": text,
                        "cer": round(c, 4), "exact": int(c == 0.0), "conf": round(conf, 1)})
        return out

    def relabel(src: list[dict], setting: str) -> list[dict]:
        return [{**r, "setting": setting} for r in src]

    rows += read("oracle_color", rectify(img, gt, tpl))

    t = time.perf_counter()
    loc = localize(img)
    fr["t_localize"] = round(time.perf_counter() - t, 3)
    rows += read("detected_color", rectify(img, loc.quad, tpl) if loc is not None else None)
    fr["err_detected"] = doc_corner_error(loc.quad if loc is not None else None, gt)

    # edge-line refinement + orientation by template
    t = time.perf_counter()
    q_edge = None
    fr["orient_template_ok"] = fr["orient_osd"] = ""
    if loc is not None:
        refined = refine_corners(img, loc.quad)
        o = orient_by_template(img, refined, tpl)
        q_edge = o.quad
        fr["orient_template_ok"] = int(o.shift == correct_shift(refined, gt))
        if use_osd:
            # template-free alternative: landscape order, then Tesseract OSD decides 0 / 180
            q = order_quad(refined)
            k0 = 0 if np.linalg.norm(q[1] - q[0]) >= np.linalg.norm(q[3] - q[0]) else 1
            land = np.roll(q, -k0, axis=0)
            rot = osd_rotation(rectify(img, land, tpl))
            if rot is None or rot in (90, 270):
                fr["orient_osd"] = "unsure"
            else:
                pred = (k0 + (2 if rot == 180 else 0)) % 4
                fr["orient_osd"] = int(pred == correct_shift(refined, gt))
    fr["t_refine_orient"] = round(time.perf_counter() - t, 3)
    v_edge = verify(img, q_edge, tpl) if q_edge is not None else -1.0

    t = time.perf_counter()
    kp = locate_by_keypoints(img, tpl)
    fr["t_keypoints"] = round(time.perf_counter() - t, 3)
    q_kp = kp[0] if kp is not None else None
    fr["kp_inliers"] = kp[1] if kp is not None else 0
    v_kp = verify(img, q_kp, tpl) if q_kp is not None else -1.0

    canvas_edge = rectify(img, q_edge, tpl) if q_edge is not None else None
    canvas_kp = rectify(img, q_kp, tpl) if q_kp is not None else None
    rows_edge = read("s3_edge", canvas_edge)
    rows_kp = read("s3_kp", canvas_kp)
    rows += rows_edge + rows_kp

    if q_edge is None and q_kp is None:
        best_from, q_best, canvas_best, rows_best = "none", None, None, relabel(rows_edge, "s3_best")
    elif v_kp > v_edge:
        best_from, q_best, canvas_best, rows_best = "kp", q_kp, canvas_kp, relabel(rows_kp, "s3_best")
    else:
        best_from, q_best, canvas_best, rows_best = "edge", q_edge, canvas_edge, relabel(rows_edge, "s3_best")
    rows += rows_best

    t = time.perf_counter()
    fr["ecc_accepted"] = fr["ecc_ncc_before"] = fr["ecc_ncc_after"] = ""
    canvas_ecc = canvas_best
    if canvas_best is not None:
        reg = register_to_template(canvas_best, tpl)
        canvas_ecc = apply_registration(canvas_best, reg)
        fr.update(ecc_accepted=int(reg.accepted), ecc_ncc_before=round(reg.ncc_before, 4),
                  ecc_ncc_after=round(reg.ncc_after, 4))
    fr["t_ecc"] = round(time.perf_counter() - t, 3)
    rows_ecc = read("s3_best_ecc", canvas_ecc) if fr.get("ecc_accepted") == 1 \
        else relabel(rows_best, "s3_best_ecc")
    rows += rows_ecc

    if canvas_ecc is not None:
        gray = cv2.cvtColor(canvas_ecc, cv2.COLOR_BGR2GRAY)
        lv = sharpness(gray)
        fr["sharp_lapvar"] = round(lv, 2)
        fr["sharp_norm"] = round(lv / max(float(gray.var()), 1.0), 5)
    else:
        fr["sharp_lapvar"] = fr["sharp_norm"] = ""
    fr["frame_cer_best_ecc"] = round(float(np.mean([r["cer"] for r in rows_ecc])), 4) if rows_ecc else ""
    fr.update(err_edge=doc_corner_error(q_edge, gt), err_kp=doc_corner_error(q_kp, gt),
              err_best=doc_corner_error(q_best, gt), v_edge=round(v_edge, 4), v_kp=round(v_kp, 4),
              best_from=best_from, seconds=round(time.perf_counter() - t0, 2))
    return fr, rows


def corner_stats(frames: list[dict], key: str) -> dict:
    v = np.array([float(f[key]) if f[key] != "" else np.inf for f in frames])
    return {"n": int(v.size), "median_px": round(float(np.median(v)), 1),
            "within_5px": round(float(np.mean(v < 5)), 4),
            "within_10px": round(float(np.mean(v < 10)), 4),
            "within_20px": round(float(np.mean(v < 20)), 4),
            "failed": round(float(np.mean(~np.isfinite(v))), 4)}


def blur_gate(frames: list[dict]) -> dict:
    fs = [f for f in frames if f["sharp_lapvar"] != "" and f["frame_cer_best_ecc"] != ""]
    unread = [float(f["frame_cer_best_ecc"]) >= UNREADABLE_CER for f in fs]
    out: dict = {"n_frames": len(fs), "unreadable_cer": UNREADABLE_CER,
                 "unreadable_rate": round(float(np.mean(unread)), 4) if fs else None,
                 "auc": {m: round(auc([float(f[m]) for f in fs], unread), 4)
                         for m in ("sharp_lapvar", "sharp_norm")}}
    metric = max(out["auc"], key=lambda m: out["auc"][m])
    vals = np.array([float(f[metric]) for f in fs])
    cer = np.array([float(f["frame_cer_best_ecc"]) for f in fs])
    un = np.array(unread)
    table, chosen = [], None
    for pct in range(1, 31):
        thr = float(np.percentile(vals, pct))
        rej = vals < thr
        if rej.sum() == 0:
            continue
        row = {"percentile": pct, "threshold": round(thr, 5), "reject_rate": round(float(rej.mean()), 4),
               "precision_unreadable": round(float(un[rej].mean()), 4),
               "recall_unreadable": round(float(un[rej].sum() / max(un.sum(), 1)), 4),
               "frame_cer_kept": round(float(cer[~rej].mean()), 4),
               "frame_cer_rejected": round(float(cer[rej].mean()), 4)}
        table.append(row)
        if row["precision_unreadable"] >= GATE_PRECISION:
            chosen = row                      # keep the largest threshold meeting the rule
    out.update(metric=metric, rule=f"largest dev threshold whose rejected frames are "
                                   f">= {GATE_PRECISION:.0%} unreadable", chosen=chosen, table=table)
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--split", choices=("dev", "test"), default="dev")
    ap.add_argument("--final-test-run", action="store_true")
    ap.add_argument("--types", nargs="*")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    ap.add_argument("--tag", default="")
    args = ap.parse_args(argv)
    if args.split == "test" and not args.final_test_run:
        ap.error("the test split is evaluated once, at the end: add --final-test-run")

    langs = tesseract_langs()
    print(f"tesseract {tesseract_version()}  python {platform.python_version()}  "
          f"opencv {cv2.__version__}")
    if LANG not in langs:
        raise SystemExit(f"Tesseract language '{LANG}' is not installed")
    use_osd = "osd" in langs
    if not use_osd:
        print("note: Tesseract 'osd' data not installed; template-free orientation not measured")
    types = load_splits()[args.split]
    if args.types:
        bad = sorted(set(args.types) - set(types))
        if bad:
            ap.error(f"not in the {args.split} split: {bad}")
        types = args.types
    frames = list_frames(types)
    if not frames:
        raise SystemExit("no frames found under data/raw/midv500")
    print(f"{args.split}: {len(types)} doc types, {len(frames)} frames, {args.workers} workers")

    t0 = time.perf_counter()
    field_rows: list[dict] = []
    frame_rows: list[dict] = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futs = [pool.submit(run_frame, f, use_osd) for f in frames]
        for i, fut in enumerate(as_completed(futs), 1):
            fr, rows = fut.result()
            frame_rows.append(fr)
            field_rows.extend(rows)
            if i % 25 == 0 or i == len(frames):
                el = time.perf_counter() - t0
                print(f"  {i}/{len(frames)} frames  {el:.0f} s  "
                      f"(~{el / i * (len(frames) - i):.0f} s left)", flush=True)
    frame_rows.sort(key=lambda r: (r["doctype"], r["frame"]))
    field_rows.sort(key=lambda r: (r["setting"], r["doctype"], r["frame"], r["field"]))

    sfx = f"{args.split}{'_' + args.tag if args.tag else ''}"
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    for name, cols, rows in ((f"stage3_fields_{sfx}.csv", FIELD_COLS, field_rows),
                             (f"stage3_frames_{sfx}.csv", FRAME_COLS, frame_rows)):
        with (RESULTS_DIR / name).open("w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=cols)
            w.writeheader()
            w.writerows(rows)

    conds = sorted({f["condition"] for f in frame_rows})
    corners = {k: {"all": corner_stats(frame_rows, k),
                   **{c: corner_stats([f for f in frame_rows if f["condition"] == c], k)
                      for c in conds}}
               for k in ("err_detected", "err_edge", "err_kp", "err_best")}
    ot = [f["orient_template_ok"] for f in frame_rows if f["orient_template_ok"] != ""]
    oo = [f["orient_osd"] for f in frame_rows if f["orient_osd"] != ""]
    summary = {
        "split": args.split, "doctypes": types, "n_frames": len(frames),
        "tesseract": tesseract_version(), "opencv": cv2.__version__, "lang": LANG,
        "python": platform.python_version(), "platform": platform.platform(),
        "seconds": round(time.perf_counter() - t0, 1),
        "settings": by_setting(field_rows),
        "paired": [paired_diff(field_rows, a, b) for a, b in (
            ("s3_best_ecc", "oracle_color"), ("s3_best_ecc", "detected_color"),
            ("s3_best", "s3_edge"), ("s3_best", "s3_kp"), ("s3_best_ecc", "s3_best"),
            ("s3_edge", "detected_color"))],
        "corner_error_px": corners,
        "best_from": {k: sum(f["best_from"] == k for f in frame_rows) for k in ("edge", "kp", "none")},
        "orientation": {
            "template_accuracy": round(float(np.mean(ot)), 4) if ot else None, "n_template": len(ot),
            "osd_accuracy": round(float(np.mean([o == 1 for o in oo])), 4) if oo else None,
            "osd_unsure_rate": round(float(np.mean([o == "unsure" for o in oo])), 4) if oo else None,
            "n_osd": len(oo)},
        "ecc_acceptance_rate": round(float(np.mean([f["ecc_accepted"] == 1 for f in frame_rows
                                                    if f["ecc_accepted"] != ""])), 4),
        "timing_mean_s": {k: round(float(np.mean([f[k] for f in frame_rows])), 3)
                          for k in ("t_localize", "t_refine_orient", "t_keypoints", "t_ecc")},
        "blur_gate": blur_gate(frame_rows),
    }
    out = RESULTS_DIR / f"stage3_summary_{sfx}.json"
    out.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    print("\nmean field CER [95% CI]   exact-match rate")
    for s in SETTINGS:
        o = summary["settings"][s]["overall"]
        print(f"  {s:15s} {o['mean_cer']:.3f} [{o['cer_ci95'][0]:.3f}, {o['cer_ci95'][1]:.3f}]"
              f"   {o['exact_rate']:.1%}")
    print("corners within 10 px: " + ", ".join(
        f"{k[4:]} {v['all']['within_10px']:.0%}" for k, v in corners.items()))
    o = summary["orientation"]
    print(f"orientation: template {o['template_accuracy']}, OSD {o['osd_accuracy']} "
          f"(unsure {o['osd_unsure_rate']})")
    g = summary["blur_gate"]
    print(f"blur gate: AUC {g['auc']}, chosen {g['chosen']}")
    print(f"wrote results/stage3_*_{sfx}.* in {summary['seconds']:.0f} s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
