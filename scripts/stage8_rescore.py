"""Stage 8 re-scoring: drop placeholder fields from the existing test results. No OCR is re-run.

After the one-time test run, the field `29_irn_drvlic` scored 1.0 under every setting. Its
"Latin" fields all have the ground-truth value "*": MIDV-500 annotates its Persian-script
text with a "*" placeholder, and the Latin-script check (no non-Latin letters) let them
through because "*" contains no letters at all. The same placeholder appears in
4 of 19 fields of the dev type 18_dza_passport. A lone "-" (an empty-field marker, one field
in each of 13_deu_drvlic_old, 35_nor_drvlic, 36_pol_drvlic) carries no text either.

This script recomputes every Stage 8 summary from results/stage8_fields_*_test.csv, keeping
only fields whose ground truth contains at least one letter or digit
(docprep.midv.Field.scoreable). The as-run numbers stay in results/stage8_summary_test.json;
the corrected ones go to results/stage8_summary_test_rescored.json.

Run:  uv run python scripts/stage8_rescore.py
"""
from __future__ import annotations

import csv
import json
import sys

from docprep.evaluation import by_setting, paired_diff
from docprep.paths import RESULTS_DIR

COMPARISONS = [("final", "raw_full"), ("final", "oracle_base"), ("final", "abl_no_preproc"),
               ("abl_stage1_geometry", "final"), ("abl_oracle_geometry", "final"),
               ("abl_no_gate", "final"), ("abl_no_division", "final"), ("abl_base_reading", "final")]


def scoreable(gt: str) -> bool:
    return any(c.isalnum() for c in gt)


def summarise(rows: list[dict]) -> dict:
    settings = sorted({r["setting"] for r in rows})
    return {
        "n_fields_final": sum(r["setting"] == "final" for r in rows),
        "settings": by_setting(rows, keys=("condition", "device", "doctype", "ftype")),
        "paired_cer": {f"{a} - {b}": paired_diff(rows, a, b) for a, b in COMPARISONS
                       if a in settings and b in settings},
        "paired_exact": {f"{a} - {b}": paired_diff([{**r, "cer": r["exact"]} for r in rows], a, b)
                         for a, b in COMPARISONS if a in settings and b in settings},
    }


def main() -> int:
    out: dict = {"rule": "fields whose ground truth has no letter or digit are excluded",
                 "sets": {}, "dropped": {}}
    for name in ("midv500", "stress", "midv2019"):
        path = RESULTS_DIR / f"stage8_fields_{name}_test.csv"
        if not path.exists():
            continue
        rows = list(csv.DictReader(path.open(encoding="utf-8")))
        kept = [r for r in rows if scoreable(r["gt"])]
        dropped = [r for r in rows if not scoreable(r["gt"]) and r["setting"] == "final"]
        out["dropped"][name] = {"n_field_instances": len(dropped),
                                "doctypes": sorted({r["doctype"] for r in dropped})}
        groups: dict[str, list[dict]] = {}
        for r in kept:
            groups.setdefault(r["stress"], []).append(r)
        if name == "midv2019":
            for cond in ("low_light", "distorted"):
                groups[f"{cond}"] = [r for r in kept if r["condition"] == cond]
        out["sets"][name] = {k: summarise(v) for k, v in groups.items()}
    (RESULTS_DIR / "stage8_summary_test_rescored.json").write_text(
        json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    for name, sets in out["sets"].items():
        print(f"\n[{name}] dropped {out['dropped'][name]}")
        for k, s in sets.items():
            fin = s["settings"]["final"]["overall"]
            print(f"  {k}: final {fin['mean_cer']:.3f} [{fin['cer_ci95'][0]:.3f}, {fin['cer_ci95'][1]:.3f}]"
                  f"  exact {fin['exact_rate']:.1%}  ({s['n_fields_final']} fields)")
            for lab, p in s["paired_cer"].items():
                print(f"      {lab:34s} {p['mean_diff']:+.3f} [{p['ci95'][0]:+.3f}, {p['ci95'][1]:+.3f}]")
    return 0


if __name__ == "__main__":
    sys.exit(main())
