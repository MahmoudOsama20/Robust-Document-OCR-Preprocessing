"""Figures for docs/threshold_decision.md (Stage 5 binarization bake-off).

  results/figures/stage5_threshold_heatmap.png   paired CER difference of every method to the
      non-binarized reference (color_div31), real frames and the three stress conditions;
      from results/stage5_summary_{eval,stress}_dev.json
  results/figures/stage5_threshold_gallery.png   one field under every external method on a
      real frame and the same frame with synthetic shadow / dim light (tuned parameters from
      results/stage5_tuned_dev.json; frame data/raw/midv500/01_alb_id TS01_15, a dev frame)

Run:  uv run python scripts/make_stage5_figures.py
"""
from __future__ import annotations

import json

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm

from docprep.binarize import binarize, otsu
from docprep.geometry import locate_document
from docprep.midv import list_frames, load_template
from docprep.paths import RESULTS_DIR
from docprep.photometric import prepare_canvas
from docprep.rectify import crop_field, field_on_canvas, rectify
from docprep.stress import apply_stress

TEXT = "#191919"
TEXT2 = "#666666"
LABELS = {
    "tess_lep_otsu": "Tesseract Leptonica adaptive Otsu", "tess_otsu": "Tesseract Otsu (default)",
    "tess_sauvola": "Tesseract Sauvola", "adapt_gauss": "Adaptive Gaussian",
    "adapt_mean": "Adaptive mean", "wolf": "Wolf-Jolion", "sauvola": "Sauvola",
    "bradley": "Bradley-Roth", "niblack": "Niblack", "otsu": "Otsu (per field)",
}
# diverging: blue (better) <-> neutral gray <-> red (worse)
CMAP = LinearSegmentedColormap.from_list("div", ["#1b64be", "#84b9f3", "#efefef", "#f2a3a3", "#c23b3c"])


def heatmap() -> None:
    ev = json.loads((RESULTS_DIR / "stage5_summary_eval_dev.json").read_text(encoding="utf-8"))
    st = json.loads((RESULTS_DIR / "stage5_summary_stress_dev.json").read_text(encoding="utf-8"))
    methods = sorted(LABELS, key=lambda m: ev["paired_vs_color_div31"][m]["mean_diff"])
    cols = [("Real photos\n(frames 15+25)", lambda m: ev["paired_vs_color_div31"][m]),
            ("Dim\n(synthetic)", lambda m: st["results"]["dim"]["paired_vs_color_div31"][m]),
            ("Cast shadow\n(synthetic)", lambda m: st["results"]["shadow"]["paired_vs_color_div31"][m]),
            ("Dim + shadow\n(synthetic)", lambda m: st["results"]["both"]["paired_vs_color_div31"][m])]
    vals = np.array([[get(m)["mean_diff"] for _, get in cols] for m in methods])
    sig = np.array([[get(m)["ci95"][0] > 0 or get(m)["ci95"][1] < 0 for _, get in cols]
                    for m in methods])
    fig, ax = plt.subplots(figsize=(8.6, 5.6), dpi=150)
    lim = 0.15
    ax.imshow(np.clip(vals, -lim, lim), cmap=CMAP, norm=TwoSlopeNorm(0, -lim, lim), aspect="auto")
    # 2 px surface gaps between cells
    for x in np.arange(-0.5, len(cols), 1):
        ax.axvline(x, color="white", lw=2)
    for y in np.arange(-0.5, len(methods), 1):
        ax.axhline(y, color="white", lw=2)
    for i in range(len(methods)):
        for j in range(len(cols)):
            v = vals[i, j]
            ink = "white" if abs(v) > 0.09 else TEXT
            ax.text(j, i, f"{v:+.3f}{'' if sig[i, j] else ' ns'}", ha="center", va="center",
                    fontsize=9, color=ink)
    ax.set_xticks(range(len(cols)), [c for c, _ in cols], fontsize=9, color=TEXT)
    ax.set_yticks(range(len(methods)), [LABELS[m] for m in methods], fontsize=9, color=TEXT)
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.xaxis.tick_top()
    ax.set_title("Field CER difference vs. no external binarization (colour + background division)\n"
                 "blue = fewer errors, red = more; ns = 95% CI includes 0",
                 fontsize=10, color=TEXT, pad=38, loc="left")
    fig.text(0.01, 0.01, "Dev split. Real: 7,004 fields; stress: 1,735 fields per condition. "
             "Paired, clip-clustered bootstrap. Source: results/stage5_summary_{eval,stress}_dev.json",
             fontsize=7, color=TEXT2)
    fig.tight_layout()
    out = RESULTS_DIR / "figures" / "stage5_threshold_heatmap.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, facecolor="white")
    print("wrote", out)


def gallery(doctype: str = "01_alb_id", frame: str = "TS01_15", field: str = "field03") -> None:
    tuned = json.loads((RESULTS_DIR / "stage5_tuned_dev.json").read_text(encoding="utf-8"))
    ref = next(f for f in list_frames([doctype]) if f.name == frame)
    tpl = load_template(doctype)
    img = ref.image()
    loc = locate_document(img, tpl)
    assert loc is not None
    canvas = rectify(img, loc.quad, tpl)
    fld = next(f for f in tpl.fields if f.name == field)
    box = field_on_canvas(fld, tpl)
    conds = [("Real photo", canvas),
             ("Synthetic cast shadow", apply_stress(canvas, "shadow", f"{doctype}/{frame}")),
             ("Synthetic dim light", apply_stress(canvas, "dim", f"{doctype}/{frame}"))]
    rows = ["input", "otsu", "adapt_gauss", "adapt_mean", "sauvola", "wolf", "bradley", "niblack"]
    fig, axes = plt.subplots(len(rows), len(conds), figsize=(10, 7.6), dpi=150)
    for j, (cname, cv) in enumerate(conds):
        gray = prepare_canvas(cv, "lum_div31")
        raw_gray = cv2.cvtColor(cv, cv2.COLOR_BGR2GRAY)
        for i, m in enumerate(rows):
            if m == "input":
                im = crop_field(raw_gray, box)
            elif m == "otsu":
                im = otsu(crop_field(gray, box))
            else:
                im = crop_field(binarize(gray, m, tuned[m]["params"]), box)
            ax = axes[i, j]
            ax.imshow(im, cmap="gray", vmin=0, vmax=255)
            ax.set_xticks([])
            ax.set_yticks([])
            for s in ax.spines.values():
                s.set_color("#d0d0d0")
            if i == 0:
                ax.set_title(cname, fontsize=10, color=TEXT)
            if j == 0:
                label = "Input (gray)" if m == "input" else LABELS[m]
                ax.set_ylabel(label, fontsize=8, color=TEXT, rotation=0, ha="right", va="center")
    fig.suptitle(f"One field ({fld.value!r}) under each external method, tuned parameters. "
                 f"Binarized rows use the background-divided gray card.", fontsize=9, color=TEXT,
                 x=0.01, ha="left")
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.97))
    out = RESULTS_DIR / "figures" / "stage5_threshold_gallery.png"
    fig.savefig(out, facecolor="white")
    print("wrote", out)


if __name__ == "__main__":
    heatmap()
    gallery()
