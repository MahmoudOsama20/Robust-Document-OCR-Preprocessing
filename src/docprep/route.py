"""Localization confidence (docs/PHASE_B.md rules 17-20): read the raw photo when the card
position the pipeline found is doubtful.

`choose_rule` picks the rule on dev from localization alone (the target is a corner error above
0.10 of the card diagonal); `trusted` applies it; `routed_rows` builds the `<engine>:routed`
setting from readings that already exist for `raw` and `card_prep`.
"""
from __future__ import annotations

from dataclasses import dataclass
from itertools import pairwise

import numpy as np

MISLOCATED = 0.10
# signal -> True when a high value means a doubtful position
SIGNALS = {"pack_score": False, "pack_aspect_err": True, "pack_min_angle": False}
PAIR = ("pack_score", "pack_aspect_err")
PAIR_MIN_GAIN = 0.02


@dataclass(frozen=True)
class Rule:
    """Route to the raw photo if any listed signal is on its doubtful side of its threshold."""
    thresholds: tuple[tuple[str, float], ...]
    j: float = 0.0
    tpr: float = 0.0
    fpr: float = 0.0

    def doubtful(self, sig: dict) -> bool:
        return any((sig[k] > t) if SIGNALS[k] else (sig[k] < t) for k, t in self.thresholds)

    def as_dict(self) -> dict:
        return {"thresholds": {k: t for k, t in self.thresholds}, "youden_j": self.j,
                "routed_mislocated": self.tpr, "routed_well_located": self.fpr,
                "doubtful_if": {k: ("above" if SIGNALS[k] else "below") for k, _ in self.thresholds}}


def trusted(rule: Rule, located: bool, sig: dict | None) -> bool:
    """Read the card? Only when a card was found and the rule does not doubt its position."""
    return bool(located) and sig is not None and not rule.doubtful(sig)


def _cuts(values: list[float]) -> list[float]:
    v = sorted(set(values))
    return [(a + b) / 2 for a, b in pairwise(v)]


def _score(rule: Rule, frames: list[dict]) -> Rule:
    bad = [f for f in frames if f["pack_corner_error"] > MISLOCATED]
    good = [f for f in frames if f["pack_corner_error"] <= MISLOCATED]
    tpr = sum(rule.doubtful(f) for f in bad) / len(bad)
    fpr = sum(rule.doubtful(f) for f in good) / len(good)
    return Rule(rule.thresholds, round(tpr - fpr, 4), round(tpr, 4), round(fpr, 4))


def _best(rules: list[Rule], frames: list[dict]) -> Rule:
    scored = [_score(r, frames) for r in rules]
    routed = {r: sum(r.doubtful(f) for f in frames) for r in scored}
    return max(scored, key=lambda r: (r.j, -routed[r]))


def _best_pair(frames: list[dict]) -> Rule:
    """Same criterion as `_best` over every pair of cuts, vectorised over the second signal."""
    a, b = PAIR
    va = np.array([f[a] for f in frames]); vb = np.array([f[b] for f in frames])
    bad = np.array([f["pack_corner_error"] > MISLOCATED for f in frames])
    ca, cb = np.array(_cuts(list(va))), np.array(_cuts(list(vb)))
    db = (vb[:, None] > cb[None, :]) if SIGNALS[b] else (vb[:, None] < cb[None, :])
    best = None
    for x in ca:
        da = (va > x) if SIGNALS[a] else (va < x)
        routed = da[:, None] | db
        tpr = routed[bad].mean(axis=0); fpr = routed[~bad].mean(axis=0)
        j = np.round(tpr - fpr, 4); n = routed.sum(axis=0)
        k = int(np.lexsort((n, -j))[0])                     # highest J, then fewest routed
        cand = (float(j[k]), -int(n[k]), float(x), float(cb[k]))
        if best is None or cand[:2] > best[:2]:
            best = cand
    return _score(Rule(((a, best[2]), (b, best[3]))), frames)


def choose_rule(frames: list[dict]) -> dict:
    """Rule 18. `frames`: located dev frames with the `pack_` signals and `pack_corner_error`."""
    frames = [f for f in frames if f.get("pack_score") is not None]
    singles = {k: _best([Rule(((k, c),)) for c in _cuts([f[k] for f in frames])], frames)
               for k in SIGNALS}
    best_single = max(singles.values(), key=lambda r: r.j)
    pair = _best_pair(frames)
    chosen = pair if pair.j >= best_single.j + PAIR_MIN_GAIN else best_single
    return {"chosen": chosen, "singles": {k: r.as_dict() for k, r in singles.items()},
            "pair": pair.as_dict(), "n_frames": len(frames),
            "n_mislocated": sum(f["pack_corner_error"] > MISLOCATED for f in frames)}


def routed_rows(rows: list[dict], engine: str, trust: dict[tuple[str, str, str], bool]) -> list[dict]:
    """`<engine>:routed`: each frame's `card_prep` rows if trusted, else its `raw` rows.
    `trust` is keyed by (doctype, clip, frame) like the field rows."""
    out = []
    for r in rows:
        key = (r["doctype"], r["clip"], r["frame"])
        use = f"{engine}:card_prep" if trust.get(key, False) else f"{engine}:raw"
        if r["setting"] == use:
            out.append({**r, "setting": f"{engine}:routed"})
    return out
