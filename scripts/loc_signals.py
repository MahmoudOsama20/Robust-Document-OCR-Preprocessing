"""Phase B/E: how sure is the pipeline that it found the card in the right place?

Re-runs the frozen localization (`geometry.locate_document`) on every **dev** photo and records
the signals the pipeline has at run time, so a confidence rule ("read the raw photo when the
card location is doubtful") can be designed on dev. Nothing here uses the annotated corners
except the last column, `corner_error` (largest located-vs-annotated corner distance over the
card diagonal), which is the target the rule tries to predict and is never an input to it.

Signals per located frame:
  score          masked template correlation of the chosen candidate (what the pipeline ranks by)
  source         "kp" (keypoints) or "edge" (contour + refined edges)
  kp_score, edge_score, kp_inliers   both candidates, when they exist
  margin         chosen score minus the other candidate's score (None if only one)
  agree          largest corner distance between the two candidates / card diagonal (None if one)
  area_frac      card area / photo area
  aspect_err     |log(quad aspect / template aspect)|
  view_err       how far the corners are from any flat card seen in perspective (docs/PHASE_E.md)
  min_angle      smallest interior corner angle, degrees
  outside_frac   largest distance of a corner outside the photo / card diagonal (0 if all inside)

Second set, prefixed `pack_`: the same score and geometry for the card position stored in the
pack (`frames.jsonl`), which is what every benchmark reading was made from and what the test
cards were cut with. These are deterministic (template correlation and geometry of a fixed quad),
unlike a fresh run, whose keypoint RANSAC is not seeded and changes the choice on a few frames.
A confidence rule is designed and applied on the `pack_` signals.

By default only the dev split is read. The test and MIDV-2019 frames are scored once, in the
single test pass, with the rule already frozen (docs/PHASE_B.md rules 10 and 20):
    uv run python scripts/loc_signals.py --set test --frozen-rule-confirmed
    uv run python scripts/loc_signals.py --set midv2019 --frozen-rule-confirmed

Run on the lab PC, in the project folder (about 10-15 minutes on 4-8 cores):
    uv run python scripts/loc_signals.py
Output: results/phase_b/loc_signals_dev.jsonl and a short check printed at the end.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

os.environ.setdefault("OMP_THREAD_LIMIT", "1")

import numpy as np

from docprep.geometry import (
    locate_by_keypoints,
    orient_by_template,
    refine_corners,
    verify,
)
from docprep.midv import MIDV500_DIR, MIDV2019_DIR, list_frames, load_template
from docprep.paths import REPO_ROOT
from docprep.route import view_error


def corner_error(quad: np.ndarray, gt: np.ndarray) -> float:
    q, g = np.asarray(quad, float), np.asarray(gt, float)
    diag = float(np.hypot(*(g[2] - g[0])))
    return float(np.linalg.norm(q - g, axis=1).max() / diag)


def geometry_signals(quad: np.ndarray, shape: tuple[int, ...], tpl_aspect: float) -> dict:
    q = np.asarray(quad, float)
    h, w = shape[:2]
    diag = float(np.hypot(*(q[2] - q[0])))
    area = 0.5 * abs(np.dot(q[:, 0], np.roll(q[:, 1], -1)) - np.dot(q[:, 1], np.roll(q[:, 0], -1)))
    top, bottom = np.linalg.norm(q[1] - q[0]), np.linalg.norm(q[2] - q[3])
    left, right = np.linalg.norm(q[3] - q[0]), np.linalg.norm(q[2] - q[1])
    aspect = (top + bottom) / max(left + right, 1e-6)
    angles = []
    for k in range(4):
        a, b = q[k - 1] - q[k], q[(k + 1) % 4] - q[k]
        cos = np.dot(a, b) / max(np.linalg.norm(a) * np.linalg.norm(b), 1e-9)
        angles.append(float(np.degrees(np.arccos(np.clip(cos, -1, 1)))))
    out = np.maximum(np.maximum(-q[:, 0], q[:, 0] - (w - 1)), np.maximum(-q[:, 1], q[:, 1] - (h - 1)))
    return {"area_frac": round(area / (w * h), 4),
            "aspect_err": round(abs(float(np.log(aspect / tpl_aspect))), 4),
            "view_err": round(view_error(q, (w, h), tpl_aspect), 4),
            "min_angle": round(min(angles), 2),
            "outside_frac": round(max(0.0, float(out.max())) / max(diag, 1e-6), 4)}


def signals(item: tuple) -> dict:
    """Same candidates and the same choice as `geometry.locate_document` (kept in step by the
    `matches_pack` check), with every intermediate kept."""
    from docprep.localize import localize
    fid, doctype, name, root = item[:4]
    pack_quad = item[4] if len(item) > 4 else None
    tpl_root = item[5] if len(item) > 5 else root
    ref = next(f for f in list_frames([doctype], Path(root)) if f.name == name)
    tpl = load_template(doctype, Path(tpl_root))
    img = ref.image()
    rec: dict = {"id": fid}
    if pack_quad is not None:
        pq = np.asarray(pack_quad, np.float32)
        rec.update(pack_score=round(float(verify(img, pq, tpl)), 4),
                   **{"pack_" + k: v for k, v in geometry_signals(pq, img.shape, tpl.width / tpl.height).items()},
                   pack_corner_error=round(corner_error(pq, ref.quad()), 4))     # target, not a signal
    cands = {}
    kp = locate_by_keypoints(img, tpl)
    if kp is not None:
        cands["kp"] = (kp[0], verify(img, kp[0], tpl))
        rec["kp_inliers"] = int(kp[1])
    loc = localize(img)
    if loc is not None:
        o = orient_by_template(img, refine_corners(img, loc.quad), tpl)
        cands["edge"] = (o.quad, verify(img, o.quad, tpl))
    if not cands:
        rec["located"] = 0
        return rec
    src = max(cands, key=lambda s: (cands[s][1], s == "edge"))     # ties -> edge, as frozen
    quad, score = cands[src]
    other = [s for s in cands if s != src]
    rec.update(located=1, source=src, score=round(float(score), 4),
               kp_score=round(float(cands["kp"][1]), 4) if "kp" in cands else None,
               edge_score=round(float(cands["edge"][1]), 4) if "edge" in cands else None,
               margin=round(float(score - cands[other[0]][1]), 4) if other else None,
               agree=round(corner_error(cands[other[0]][0], quad), 4) if other else None,
               quad=np.asarray(quad).round(2).tolist(),
               **geometry_signals(quad, img.shape, tpl.width / tpl.height))
    rec["corner_error"] = round(corner_error(quad, ref.quad()), 4)        # target, not a signal
    return rec


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--frames", type=Path, default=REPO_ROOT / "dist" / "kaggle" / "frames.jsonl")
    ap.add_argument("--set", default="dev", choices=("dev", "test", "midv2019"))
    ap.add_argument("--frozen-rule-confirmed", action="store_true",
                    help="required for test / midv2019: the single test pass, rule frozen")
    ap.add_argument("--out", type=Path, default=None, help="default results/phase_b/loc_signals_<set>.jsonl")
    ap.add_argument("--root", type=Path, default=None, help="frames folder (default: by set)")
    ap.add_argument("--tpl-root", type=Path, default=MIDV500_DIR, help="MIDV-500 folder (templates)")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    ap.add_argument("--limit", type=int, default=None, help="(debug) first N frames only")
    args = ap.parse_args(argv)

    if args.set != "dev" and not args.frozen_rule_confirmed:
        sys.exit(f"--set {args.set} is part of the single test pass: add --frozen-rule-confirmed")
    root = args.root or (MIDV2019_DIR if args.set == "midv2019" else MIDV500_DIR)
    out = args.out or REPO_ROOT / "results" / "phase_b" / f"loc_signals_{args.set}.jsonl"
    if args.set != "dev" and out.exists():
        sys.exit(f"{out} exists: the test signals are computed once")
    packed = [json.loads(line) for line in args.frames.read_text(encoding="utf-8").splitlines()]
    dev = [f for f in packed if f["set"] == args.set][: args.limit]
    if not dev:
        sys.exit(f"no {args.set} frames in {args.frames}")
    items = [(f["id"], f["doctype"], f["frame"], str(root), f.get("quad"), str(args.tpl_root)) for f in dev]
    by_id = {f["id"]: f for f in dev}
    print(f"{len(items)} {args.set} frames, {args.workers} workers", flush=True)
    rows = []
    ex = ProcessPoolExecutor(args.workers) if args.workers > 1 else None
    results = ex.map(signals, items, chunksize=2) if ex else map(signals, items)
    try:
        for k, r in enumerate(results, 1):
            p = by_id[r["id"]]
            if r["located"] and p["located"]:
                d = float(np.abs(np.asarray(r["quad"]) - np.asarray(p["quad"])).max())
                r["pack_quad_diff_px"] = round(d, 3)
                # keypoint RANSAC is not seeded: repeated calls differ by ~0.1 px; a different
                # candidate would move corners by tens of pixels (few-inlier frames jitter up to ~7 px)
                r["matches_pack"] = d < 10.0
            else:
                r["matches_pack"] = bool(r["located"] == p["located"])
            rows.append(r)
            if k % 50 == 0:
                print(f"  {k}/{len(items)}", flush=True)
    finally:
        if ex:
            ex.shutdown()
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r) + "\n")
    loc = [r for r in rows if r["located"]]
    bad = [r for r in loc if r["corner_error"] > 0.10]
    pbad = [r for r in rows if r.get("pack_corner_error") is not None and r["pack_corner_error"] > 0.10]
    diffs = sorted(r["pack_quad_diff_px"] for r in loc if "pack_quad_diff_px" in r)
    print(f"wrote {out}")
    if diffs:
        print(f"corner difference to the pack: median {diffs[len(diffs) // 2]:.3f} px, max {diffs[-1]:.3f} px")
    print(f"located {len(loc)} / {len(rows)}; same result as the pack: "
          f"{sum(r['matches_pack'] for r in rows)} / {len(rows)}; corner_error > 0.10: {len(bad)}")
    print(f"pack positions scored: {sum('pack_score' in r for r in rows)}; pack corner_error > 0.10: {len(pbad)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
