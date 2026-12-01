"""Shared evaluation helpers: aggregate field scores with clip-clustered confidence intervals."""
from __future__ import annotations

from collections import defaultdict

import numpy as np

from .stats import cluster_bootstrap_ci


def agg(rows: list[dict]) -> dict:
    cer = [float(r["cer"]) for r in rows]
    exact = [float(r["exact"]) for r in rows]
    clusters = [r["clip"] for r in rows]
    m, lo, hi = cluster_bootstrap_ci(cer, clusters)
    e, elo, ehi = cluster_bootstrap_ci(exact, clusters)
    return {"n_fields": len(rows), "n_clips": len(set(clusters)),
            "mean_cer": round(m, 4), "cer_ci95": [round(lo, 4), round(hi, 4)],
            "exact_rate": round(e, 4), "exact_ci95": [round(elo, 4), round(ehi, 4)]}


def by_setting(field_rows: list[dict], keys: tuple[str, ...] = ("condition", "device", "doctype")
               ) -> dict:
    out: dict[str, dict] = {}
    for setting in sorted({r["setting"] for r in field_rows}):
        rs = [r for r in field_rows if r["setting"] == setting]
        groups: dict[str, dict[str, list[dict]]] = defaultdict(lambda: defaultdict(list))
        for r in rs:
            for key in keys:
                groups[key][r[key]].append(r)
        out[setting] = {"overall": agg(rs),
                        **{f"by_{k}": {g: agg(v) for g, v in sorted(groups[k].items())}
                           for k in keys}}
    return out


def paired_diff(field_rows: list[dict], a: str, b: str) -> dict:
    """Mean of (CER_a - CER_b) over fields scored under both settings, clip-clustered CI."""
    idx: dict[tuple, dict[str, dict]] = defaultdict(dict)
    for r in field_rows:
        if r["setting"] in (a, b):
            idx[(r["doctype"], r["frame"], r["field"])][r["setting"]] = r
    pairs = [v for v in idx.values() if a in v and b in v]
    d = [float(v[a]["cer"]) - float(v[b]["cer"]) for v in pairs]
    m, lo, hi = cluster_bootstrap_ci(d, [v[a]["clip"] for v in pairs])
    return {"a": a, "b": b, "n_fields": len(pairs), "mean_diff": round(m, 4),
            "ci95": [round(lo, 4), round(hi, 4)]}


def auc(scores: list[float], positives: list[bool]) -> float:
    """Probability that a random positive scores lower than a random negative (ties = 0.5)."""
    s = np.asarray(scores, float)
    p = np.asarray(positives, bool)
    pos, neg = s[p], s[~p]
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    less = (pos[:, None] < neg[None, :]).sum() + 0.5 * (pos[:, None] == neg[None, :]).sum()
    return float(less / (len(pos) * len(neg)))
