"""Stage 2b: leakage-safe dev/test split by document type -> configs/splits.json.

* Split unit = document type: no card design appears in both partitions, so tuning on dev
  cannot memorise a background pattern that is then scored on test.
* Stratified by document class (ID card / passport / driving licence / other) so both
  partitions see every class; ~30% of each class goes to test.
* 09_chn_id is excluded: none of its 2 fields is in Latin script.
* 43_tur_id is forced into dev: it was already looked at in Stages 0-1.
* Deterministic (fixed seed). Run once; the file is then committed and never regenerated.

Run: uv run python scripts/stage2_make_splits.py
"""
from __future__ import annotations

import json
import random

from docprep.midv import MIDV500_DIR, SPLITS_PATH, list_doctypes, load_template

SEED = 2026
TEST_FRACTION = 0.30
FORCE_DEV = ("43_tur_id",)


def doc_class(doctype: str) -> str:
    if doctype.endswith("passport") or "passport_" in doctype:
        return "passport" if "passportcard" not in doctype else "other"
    if "drvlic" in doctype:
        return "drvlic"
    if doctype.endswith("_id") or "_id_" in doctype:
        return "id"
    return "other"


def main() -> None:
    if SPLITS_PATH.exists():
        raise SystemExit(f"{SPLITS_PATH.name} already exists; splits are frozen. "
                         "Delete it by hand only if you really mean to re-split.")
    excluded: dict[str, str] = {}
    by_class: dict[str, list[str]] = {}
    for dt in list_doctypes(MIDV500_DIR):
        n_latin = sum(f.latin for f in load_template(dt).fields)
        if n_latin == 0:
            excluded[dt] = "no Latin-script fields"
            continue
        by_class.setdefault(doc_class(dt), []).append(dt)

    rng = random.Random(SEED)
    dev: list[str] = []
    test: list[str] = []
    for cls in sorted(by_class):
        types = sorted(by_class[cls])
        rng.shuffle(types)
        pool = [t for t in types if t not in FORCE_DEV]
        n_test = max(1, round(TEST_FRACTION * len(types)))
        test += pool[:n_test]
        dev += [t for t in types if t not in pool[:n_test]]

    classes = {dt: doc_class(dt) for dt in sorted(dev + test)}
    out = {
        "seed": SEED,
        "unit": "document type",
        "dev": sorted(dev),
        "test": sorted(test),
        "excluded": excluded,
        "classes": classes,
        "counts": {p: {c: sum(classes[t] == c for t in part) for c in sorted(by_class)}
                   for p, part in (("dev", dev), ("test", test))},
    }
    SPLITS_PATH.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"dev {len(dev)} types, test {len(test)} types, excluded {list(excluded)}")
    print(json.dumps(out["counts"]))


if __name__ == "__main__":
    main()
