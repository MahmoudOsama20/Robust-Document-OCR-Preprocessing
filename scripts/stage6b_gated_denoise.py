"""Stage 6b: noise-adaptive (gated) denoising. No new OCR is needed.

Stage 6 showed that bilateral filtering helps a lot under low light (dim -0.069, dim + shadow
-0.119) but costs accuracy on real photos (+0.011) and under shadow (+0.023). Gating applies
the filter only to noisy cards: noise sigma is estimated on the rectified gray card
(Immerkaer, 1996; docprep.denoise.estimate_noise) and bilateral runs only if sigma > t.

Rule (declared in docs/PROGRESS.md before this script was run):
  * t is set WITHOUT OCR results, on the Stage 5/6 tuning frames (frame 05, tuning half):
    the value that best separates noisy cards (dim, dim + shadow) from clean ones (real,
    shadow), by balanced accuracy.
  * Both settings ('|none' and '|bilateral') were already read for every final frame in
    Stage 6 (results/stage6_fields_final_dev.csv); the gated result per frame is whichever of
    the two the gate selects.
  * Gating is adopted for the final pipeline if, for color_div31, (a) on real frames its paired
    CER difference to '|none' has an upper 95% bound below +0.005, and (b) its mean of the four
    CERs (real, dim, shadow, dim + shadow) is lower than that of '|bilateral'.

Writes results/stage6b_summary_dev.json and results/stage6b_noise_dev.csv.
Run:  uv run python scripts/stage6b_gated_denoise.py
"""
from __future__ import annotations

import csv
import json
import platform
import sys
import time
from collections import defaultdict

import cv2
import numpy as np

from docprep.denoise import estimate_noise
from docprep.evaluation import paired_diff
from docprep.midv import FrameRef, list_frames, load_splits, load_template
from docprep.paths import RESULTS_DIR
from docprep.rectify import rectify
from docprep.stress import KINDS, apply_stress

PIPELINES = ("color_div31", "tess_lep_otsu")


def half_clips(frames: list[FrameRef], suffix: str) -> list[FrameRef]:
    types = sorted({f.doctype for f in frames})
    phone = {dt: ("A" if i % 2 == 0 else "S") for i, dt in enumerate(types)}
    return [f for f in frames if f.name.endswith(suffix) and f.name[1] == phone[f.doctype]]


def sigmas(ref: FrameRef, entry: dict | None, kinds: tuple[str, ...]) -> dict[str, float]:
    if entry is None or entry.get("quad") is None:
        return {}
    tpl = load_template(ref.doctype)
    canvas = rectify(ref.image(), np.asarray(entry["quad"], np.float32), tpl)
    key = f"{ref.doctype}/{ref.name}"
    out = {}
    for k in kinds:
        c = canvas if k == "none" else apply_stress(canvas, k, key)
        out[k] = estimate_noise(cv2.cvtColor(c, cv2.COLOR_BGR2GRAY))
    return out


def best_threshold(clean: list[float], noisy: list[float]) -> tuple[float, float]:
    vals = np.sort(np.unique(np.r_[clean, noisy]))
    cuts = (vals[:-1] + vals[1:]) / 2
    c, n = np.asarray(clean), np.asarray(noisy)
    best_t, best_b = float(cuts[0]), -1.0
    for t in cuts:
        b = 0.5 * (np.mean(c <= t) + np.mean(n > t))
        if b > best_b:
            best_t, best_b = float(t), float(b)
    return best_t, best_b


def main() -> int:
    t0 = time.perf_counter()
    cache_path = RESULTS_DIR / "geometry_dev.json"
    fields_path = RESULTS_DIR / "stage6_fields_final_dev.csv"
    if not cache_path.exists() or not fields_path.exists():
        raise SystemExit("needs results/geometry_dev.json and results/stage6_fields_final_dev.csv")
    cache = json.loads(cache_path.read_text(encoding="utf-8"))
    frames = list_frames(load_splits()["dev"])

    # 1. threshold on the tuning frames, no OCR involved
    tune = half_clips(frames, "_05")
    clean, noisy, noise_rows = [], [], []
    for f in tune:
        s = sigmas(f, cache.get(f"{f.doctype}/{f.name}"), ("none",) + KINDS)
        for k, v in s.items():
            (noisy if k in ("dim", "both") else clean).append(v)
            noise_rows.append({"set": "tune", "doctype": f.doctype, "frame": f.name, "stress": k,
                               "sigma": round(v, 3)})
    t, bal = best_threshold(clean, noisy)
    print(f"threshold from {len(tune)} tuning frames: sigma > {t:.3f} -> denoise "
          f"(balanced accuracy {bal:.3f})")

    # 2. noise of every final frame / condition
    final_real = [f for f in frames if f.name.endswith(("_15", "_25"))]
    final_stress = half_clips(frames, "_15")
    gate: dict[tuple[str, str, str], bool] = {}
    for f, kinds in [(f, ("none",)) for f in final_real] + [(f, KINDS) for f in final_stress]:
        s = sigmas(f, cache.get(f"{f.doctype}/{f.name}"), kinds)
        for k, v in s.items():
            gate[(k, f.doctype, f.name)] = v > t
            noise_rows.append({"set": "final", "doctype": f.doctype, "frame": f.name, "stress": k,
                               "sigma": round(v, 3)})
    with (RESULTS_DIR / "stage6b_noise_dev.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=["set", "doctype", "frame", "stress", "sigma"])
        w.writeheader()
        w.writerows(noise_rows)

    # 3. gated rows from the Stage 6 reads
    rows = list(csv.DictReader(fields_path.open(encoding="utf-8")))
    by_key: dict[tuple, dict[str, dict]] = defaultdict(dict)
    for r in rows:
        by_key[(r["stress"], r["doctype"], r["frame"], r["field"])][r["setting"]] = r
    gated = []
    for (k, dt, fr, fld), d in by_key.items():
        on = gate.get((k, dt, fr))
        if on is None:
            continue
        for p in PIPELINES:
            src = d.get(f"{p}|bilateral" if on else f"{p}|none")
            if src is not None:
                gated.append({**src, "setting": f"{p}|gated"})
    rows += gated
    conds = ("none",) + KINDS
    by_cond = {k: [r for r in rows if r["stress"] == k and (k, r["doctype"], r["frame"]) in gate]
               for k in conds}

    def mean(name: str, k: str) -> float:
        v = [float(r["cer"]) for r in by_cond[k] if r["setting"] == name]
        return float(np.mean(v)) if v else float("nan")

    table = {}
    for p in PIPELINES:
        for d in ("none", "bilateral", "gated"):
            name = f"{p}|{d}"
            m = {k: round(mean(name, k), 4) for k in conds}
            table[name] = {"mean_cer": m, "mean_of_four": round(float(np.mean(list(m.values()))), 4)}
    paired = {k: {"gated_vs_none": paired_diff(by_cond[k], "color_div31|gated", "color_div31|none"),
                  "gated_vs_bilateral": paired_diff(by_cond[k], "color_div31|gated",
                                                    "color_div31|bilateral")} for k in conds}
    gate_rate = {k: round(float(np.mean([v for (kk, _, _), v in gate.items() if kk == k])), 4)
                 for k in conds}
    a_ok = paired["none"]["gated_vs_none"]["ci95"][1] < 0.005
    b_ok = table["color_div31|gated"]["mean_of_four"] < table["color_div31|bilateral"]["mean_of_four"]
    adopt = bool(a_ok and b_ok)
    final = "color_div31|gated" if adopt else "color_div31|bilateral"
    out = {"threshold_sigma": round(t, 4), "threshold_balanced_accuracy": round(bal, 4),
           "n_tuning_frames": len(tune), "gate_rate": gate_rate, "table": table, "paired": paired,
           "rule": {"a_real_noninferior_vs_none": a_ok, "b_mean_of_four_below_bilateral": b_ok},
           "adopt_gating": adopt, "final_pipeline": final,
           "python": platform.python_version(), "opencv": cv2.__version__,
           "seconds": round(time.perf_counter() - t0, 1)}
    (RESULTS_DIR / "stage6b_summary_dev.json").write_text(json.dumps(out, indent=2), encoding="utf-8")

    print(f"gate fires on: " + ", ".join(f"{k} {v:.0%}" for k, v in gate_rate.items()))
    print("\nmean field CER  real / dim / shadow / both / mean")
    for name, e in table.items():
        m = e["mean_cer"]
        print(f"  {name:24s} {m['none']:.3f} / {m['dim']:.3f} / {m['shadow']:.3f} / "
              f"{m['both']:.3f} / {e['mean_of_four']:.3f}")
    g = paired["none"]["gated_vs_none"]
    print(f"\nreal frames, color_div31 gated - none: {g['mean_diff']:+.4f} "
          f"[{g['ci95'][0]:+.4f}, {g['ci95'][1]:+.4f}]")
    print(f"FINAL: adopt gating = {adopt}; pipeline = {final}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
