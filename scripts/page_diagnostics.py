"""Offline diagnostics for the whole-photo comparison, from files the Kaggle notebook writes.

Needs no GPU and no images: `fields_dev_page_<engine>.csv` (one row per setting, frame, field) and
`page_texts_dev.jsonl` (the page text each setting read). It prints and writes

  * every setting's CER on frames where the pipeline found the card, with its chance floor
    (`bench.null_control_rows`, found frames only);
  * the end-to-end effect `<engine>:card_prep - <engine>:raw` split by document type, field type,
    capture condition and device, and recomputed with each capture condition left out in turn
    (with its 95% CI), so that a few document types or conditions that drive the average can be
    seen. These splits are exploratory: they describe the dev data and settle nothing.

  * with `--frames` (the pack's `frames.jsonl`), the same effects on frames where the card was
    located well and where it was mislocated: the largest distance between a located corner and
    the annotated one (same corner order), as a fraction of the card diagonal, above
    `--mislocated` (default 0.10). A "found" card can still be in the wrong place or turned.

    python scripts/page_diagnostics.py --rows fields_dev_page_*.csv --texts page_texts_dev.jsonl \
        [--frames dist/kaggle/frames.jsonl]
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import numpy as np

from docprep import bench
from docprep.evaluation import paired_diff


def frames_from_rows(rows: list[dict]) -> list[dict]:
    """Rebuild the frame list (as `frames.jsonl` has it, minus images and boxes) from field rows."""
    by_id: dict[str, dict] = {}
    seen: set[tuple[str, str]] = set()
    for r in rows:
        fid = f"{r['set']}/{r['doctype']}/{r['frame']}"
        fr = by_id.setdefault(fid, {"id": fid, "set": r["set"], "doctype": r["doctype"],
                                    "frame": r["frame"], "clip": r["clip"],
                                    "condition": r["condition"], "device": r["device"],
                                    "located": int(r["located"]), "fields": []})
        if (fid, r["field"]) not in seen:               # the same fields repeat for every setting
            seen.add((fid, r["field"]))
            fr["fields"].append({"name": r["field"], "gt": r["gt"], "ftype": r["ftype"]})
    return list(by_id.values())


def corner_error(frame: dict) -> float | None:
    """Largest located-to-annotated corner distance over the card diagonal (None if not found)."""
    if not frame.get("located") or frame.get("quad") is None:
        return None
    q, g = np.asarray(frame["quad"], float), np.asarray(frame["gt_quad"], float)
    return float(np.max(np.linalg.norm(q - g, axis=1)) / np.linalg.norm(g[0] - g[2]))


def load_texts(path: Path) -> dict[tuple[str, str], str]:
    out: dict[tuple[str, str], str] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        d = json.loads(line)
        out[(d["setting"], d["id"])] = d["text"]
    return out


def split_effect(rows: list[dict], a: str, b: str, key: str) -> dict[str, dict]:
    """Mean CER(a) - CER(b) per value of `key`, with the number of fields."""
    out: dict[str, dict] = {}
    groups: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        if r["setting"] in (a, b):
            groups[str(r[key])].append(r)
    for g, rs in sorted(groups.items()):
        ca = [r["cer"] for r in rs if r["setting"] == a]
        cb = [r["cer"] for r in rs if r["setting"] == b]
        if ca and cb and len(ca) == len(cb):
            out[g] = {"n": len(ca), "effect": round(sum(ca) / len(ca) - sum(cb) / len(cb), 4)}
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--rows", nargs="+", type=Path, required=True)
    ap.add_argument("--texts", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=Path("page_diagnostics.json"))
    ap.add_argument("--frames", type=Path, help="frames.jsonl of the pack (localization split)")
    ap.add_argument("--mislocated", type=float, default=0.10)
    ap.add_argument("--top", type=int, default=8, help="document types to list per engine")
    args = ap.parse_args(argv)

    rows: list[dict] = []
    for p in args.rows:
        rows += bench.read_rows(p)
    frames = frames_from_rows(rows)
    found_rows = [r for r in rows if r["located"]]
    null = bench.null_control_rows(frames, load_texts(args.texts))
    report: dict = {"frames": len(frames), "found": sum(f["located"] for f in frames), "settings": {}}
    sums = bench.summarise(found_rows, [])["settings"]
    nulls = bench.summarise(null, [])["settings"]
    print(f"{'setting':26s} {'CER found':>10s} {'chance':>8s}")
    for n in sorted(sums):
        c = nulls.get(n + ":null", {}).get("mean_cer")
        report["settings"][n] = {"cer_found": sums[n]["mean_cer"], "cer_ci95": sums[n]["cer_ci95"],
                                 "chance": c, "chance_ci95": nulls.get(n + ":null", {}).get("cer_ci95")}
        print(f"{n:26s} {sums[n]['mean_cer']:10.4f} {c if c is None else round(c, 4)!s:>8s}")

    report["by_doctype"], report["by_ftype"] = {}, {}
    report["by_condition"], report["by_device"], report["leave_one_condition_out"] = {}, {}, {}
    for e in sorted({n.split(":")[0] for n in sums}):
        a, b = f"{e}:card_prep", f"{e}:raw"
        if a not in sums or b not in sums:
            continue
        d = paired_diff(found_rows, a, b)
        report["by_doctype"][e] = split_effect(found_rows, a, b, "doctype")
        report["by_ftype"][e] = split_effect(found_rows, a, b, "ftype")
        worst = sorted(report["by_doctype"][e].items(), key=lambda kv: -kv[1]["effect"])[:args.top]
        best = sorted(report["by_doctype"][e].items(), key=lambda kv: kv[1]["effect"])[:3]
        print(f"\n{a} - {b} on found frames: {d['mean_diff']:+.4f} {d['ci95']}")
        print("  pipeline hurts most :", ", ".join(f"{k} {v['effect']:+.3f}" for k, v in worst))
        print("  pipeline helps most :", ", ".join(f"{k} {v['effect']:+.3f}" for k, v in best))
        print("  by field type       :", ", ".join(f"{k} {v['effect']:+.3f} (n={v['n']})"
                                                  for k, v in report["by_ftype"][e].items()))
        report["by_condition"][e] = split_effect(found_rows, a, b, "condition")
        report["by_device"][e] = split_effect(found_rows, a, b, "device")
        print("  by condition        :", ", ".join(f"{k} {v['effect']:+.3f}"
                                                  for k, v in report["by_condition"][e].items()))
        print("  by device           :", ", ".join(f"{k} {v['effect']:+.3f}"
                                                  for k, v in report["by_device"][e].items()))
        report["leave_one_condition_out"][e] = {}
        for cond in sorted({r["condition"] for r in found_rows}):
            dd = paired_diff([r for r in found_rows if r["condition"] != cond], a, b)
            report["leave_one_condition_out"][e][cond] = {
                "effect": dd["mean_diff"], "ci95": dd["ci95"], "verdict": bench.effect_label(dd["ci95"])}
        print("  without condition   :", ", ".join(
            f"{k} {v['effect']:+.3f} {v['ci95']}" for k, v in report["leave_one_condition_out"][e].items()))
        pos = sum(1 for v in report["by_doctype"][e].values() if v["effect"] > 0)
        print(f"  document types where the pipeline hurts: {pos} of {len(report['by_doctype'][e])}")
    if args.frames:
        err = {}
        for line in args.frames.read_text(encoding="utf-8").splitlines():
            fr = json.loads(line)
            err[fr["id"]] = corner_error(fr)
        for r in found_rows:
            r["_err"] = err.get(f"{r['set']}/{r['doctype']}/{r['frame']}")
        missing = sum(r["_err"] is None for r in found_rows)
        if missing:
            raise SystemExit(f"{missing} found rows have no located quad in {args.frames}")
        well = [r for r in found_rows if r["_err"] <= args.mislocated]
        off = [r for r in found_rows if r["_err"] > args.mislocated]
        nf = lambda rs: len({(r["doctype"], r["frame"]) for r in rs})
        loc: dict = {"threshold": args.mislocated, "frames_well_located": nf(well),
                     "frames_mislocated": nf(off),
                     "mislocated_by_condition": {c: nf([r for r in off if r["condition"] == c])
                                                 for c in sorted({r["condition"] for r in off})},
                     "effects": {}}
        print(f"\nlocalization: {loc['frames_well_located']} well located, "
              f"{loc['frames_mislocated']} mislocated {loc['mislocated_by_condition']}")
        for e in sorted({n.split(":")[0] for n in sums}):
            for inp in ("card_prep", "card_raw"):
                a, b = f"{e}:{inp}", f"{e}:raw"
                if a not in sums or b not in sums:
                    continue
                for lab, sub in (("well_located", well), ("mislocated", off)):
                    d = paired_diff(sub, a, b)
                    loc["effects"][f"{lab}: {a} - {b}"] = {
                        "effect": d["mean_diff"], "ci95": d["ci95"],
                        "verdict": bench.effect_label(d["ci95"])}
                    print(f"  {lab:13s} {a} - {b}: {d['mean_diff']:+.4f} {d['ci95']}")
        report["localization"] = loc
    args.out.write_text(json.dumps(report, indent=1))
    print("\nwrote", args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
