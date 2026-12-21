"""Apply the frozen localization-confidence rule (docs/PHASE_B.md rules 17-20) to whole-image
readings that already exist, and report `<engine>:routed` next to `raw` and `card_prep`.

Written and checked on dev before the test pass, so the test analysis is fixed in advance:
    uv run python scripts/route_report.py --set dev --rows fields_dev_page_*.csv
    uv run python scripts/route_report.py --set test --rows fields_test_page_*.csv
    uv run python scripts/route_report.py --set midv2019 --rows fields_test_page_*.csv
(the test notebooks write `test` and `midv2019` rows into the same `fields_test_page_*.csv`).
Inputs: the pack's `frames.jsonl` and `results/phase_b/loc_signals_<set>.jsonl`.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from docprep import bench, route
from docprep.paths import REPO_ROOT

FROZEN = route.Rule((("pack_aspect_err", 0.11565),))       # rule 19, chosen 2026-12-21


def report(set_name: str, frames: list[dict], signals: dict[str, dict], rows: list[dict]) -> dict:
    frames = [f for f in frames if f["set"] == set_name]
    trust = {(f["doctype"], f["clip"], f["frame"]):
             route.trusted(FROZEN, f["located"], signals.get(f["id"]) if f["located"] else None)
             for f in frames}
    rows = [r for r in rows if r["set"] == set_name]
    out: dict = {"set": set_name, "rule": FROZEN.as_dict()["thresholds"], "frames": len(frames),
                 "card_kept": sum(trust.values()), "engines": {}}
    bad = [s for s in signals.values() if s.get("pack_corner_error") is not None]
    out["localization"] = {
        "located": len(bad), "mislocated": sum(s["pack_corner_error"] > route.MISLOCATED for s in bad),
        "mislocated_routed": sum(s["pack_corner_error"] > route.MISLOCATED and FROZEN.doubtful(s) for s in bad),
        "well_located_routed": sum(s["pack_corner_error"] <= route.MISLOCATED and FROZEN.doubtful(s) for s in bad)}
    for e in sorted({r["setting"].split(":")[0] for r in rows}):
        mine = [r for r in rows if r["setting"].split(":")[0] == e]
        if not {f"{e}:raw", f"{e}:card_prep"} <= {r["setting"] for r in mine}:
            continue
        allr = mine + route.routed_rows(mine, e, trust)
        S = bench.summarise(allr, [(f"{e}:routed", f"{e}:raw"), (f"{e}:routed", f"{e}:card_prep"),
                                   (f"{e}:card_prep", f"{e}:raw")])
        out["engines"][e] = {
            "settings": {n: [a["mean_cer"], a["cer_ci95"], a["n_fields"]] for n, a in S["settings"].items()
                         if n.split(":")[1] in ("raw", "card_prep", "routed")},
            "effects": {k: [v["mean_diff"], v["ci95"], v["verdict"]] for k, v in S["effects"].items()}}
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--set", required=True, choices=("dev", "test", "midv2019"))
    ap.add_argument("--rows", type=Path, nargs="+", required=True)
    ap.add_argument("--frames", type=Path, default=REPO_ROOT / "dist" / "kaggle" / "frames.jsonl")
    ap.add_argument("--signals", type=Path, default=None)
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args(argv)
    sig_path = args.signals or REPO_ROOT / "results" / "phase_b" / f"loc_signals_{args.set}.jsonl"
    signals = {(s := json.loads(line))["id"]: s for line in sig_path.read_text(encoding="utf-8").splitlines()}
    frames = [json.loads(line) for line in args.frames.read_text(encoding="utf-8").splitlines()]
    rows = [r for p in args.rows for r in bench.read_rows(p)]
    rep = report(args.set, frames, signals, rows)
    out = args.out or REPO_ROOT / "results" / "phase_b" / f"route_{args.set}.json"
    out.write_text(json.dumps(rep, indent=1))
    print(json.dumps(rep["localization"]), "| card kept", rep["card_kept"], "of", rep["frames"])
    for e, d in rep["engines"].items():
        s = d["settings"]
        print(f"{e:14s} raw {s[e + ':raw'][0]:.4f}  card_prep {s[e + ':card_prep'][0]:.4f}  "
              f"routed {s[e + ':routed'][0]:.4f}  | routed-raw {d['effects'][e + ':routed - ' + e + ':raw'][2]}")
    print("wrote", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
