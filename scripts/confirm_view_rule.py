"""docs/PHASE_E.md rule 4: the one confirmation run of the perspective-aware position check.

Locates the card on MIDV-2019 photos of the 35 dev document types (steep and low light, never used
before), applies the old and the new frozen rule to the same positions, and prints the verdict.
    uv run python scripts/confirm_view_rule.py --confirm-once
Output: results/phase_e/view_confirm_signals.jsonl and view_confirm.json (written once).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from loc_signals import signals

from docprep.midv import MIDV500_DIR, MIDV2019_DIR, list_frames, load_splits
from docprep.paths import REPO_ROOT
from docprep.route import MISLOCATED, PHASE_B_RULE, VIEW_RULE

MAX_DOUBTED, MAX_CATCH_LOSS = 0.10, 0.10          # rule 4 (a) and (b)


def verdict(rows: list[dict]) -> dict:
    """`rows`: one per photo, with the condition and, if located, the signals."""
    loc = [{**r, "pack_aspect_err": r["aspect_err"], "pack_view_err": r["view_err"]}
           for r in rows if r["located"]]
    bad = [r for r in loc if r["corner_error"] > MISLOCATED]
    out: dict = {"photos": len(rows), "located": len(loc), "mislocated": len(bad), "rules": {}}
    for name, rule in (("old", PHASE_B_RULE), ("new", VIEW_RULE)):
        d = {"mislocated_caught": sum(map(rule.doubtful, bad))}
        for cond in ("distorted", "low_light"):
            good = [r for r in loc if r["condition"] == cond and r["corner_error"] <= MISLOCATED]
            d[f"well_located_doubted_{cond}"] = [sum(map(rule.doubtful, good)), len(good)]
        out["rules"][name] = d
    k, n = out["rules"]["new"]["well_located_doubted_distorted"]
    old, new = (out["rules"][x]["mislocated_caught"] for x in ("old", "new"))
    out["a_doubts_at_most_10pct_steep"] = bool(n) and k / n <= MAX_DOUBTED
    # with no mislocated card there is nothing to lose, but also nothing shown: reported as None
    out["b_catches_within_0.10_of_old"] = (old - new) / len(bad) <= MAX_CATCH_LOSS if bad else None
    out["new_rule_replaces_old"] = bool(out["a_doubts_at_most_10pct_steep"] and out["b_catches_within_0.10_of_old"])
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--confirm-once", action="store_true", help="required: this data is used once")
    ap.add_argument("--root", type=Path, default=MIDV2019_DIR)
    ap.add_argument("--tpl-root", type=Path, default=MIDV500_DIR)
    ap.add_argument("--types", nargs="*", default=None, help="(debug) default: the 35 dev types")
    ap.add_argument("--out-dir", type=Path, default=REPO_ROOT / "results" / "phase_e")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    args = ap.parse_args(argv)
    if not args.confirm_once:
        sys.exit("this is the single confirmation run: add --confirm-once")
    sig_path = args.out_dir / "view_confirm_signals.jsonl"
    if sig_path.exists():
        sys.exit(f"{sig_path} exists: the confirmation is run once")
    types = args.types or load_splits()["dev"]
    refs = {dt: list_frames([dt], args.root) for dt in types}
    if missing := [dt for dt, r in refs.items() if not r]:
        sys.exit(f"no photos for {len(missing)} of {len(types)} types, finish the download first: {missing}")
    flat = [r for v in refs.values() for r in v]
    items = [(f"{r.doctype}/{r.name}", r.doctype, r.name, str(args.root), None, str(args.tpl_root))
             for r in flat]
    print(f"{len(items)} photos, {args.workers} workers", flush=True)
    rows = []
    with ProcessPoolExecutor(args.workers) as ex:
        for k, (r, ref) in enumerate(zip(ex.map(signals, items, chunksize=2), flat, strict=True), 1):
            rows.append({**r, "condition": ref.condition})
            if k % 50 == 0:
                print(f"  {k}/{len(items)}", flush=True)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    sig_path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    rep = verdict(rows)
    (args.out_dir / "view_confirm.json").write_text(json.dumps(rep, indent=1), encoding="utf-8")
    print(json.dumps(rep, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
