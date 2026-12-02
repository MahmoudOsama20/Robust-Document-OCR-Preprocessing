"""Figures for the README (Stage 9), from the one-time test results and test photos.

  results/figures/stage9_results.png      mean field CER before (Tesseract on the raw photo)
      and after (frozen pipeline), MIDV-500 test types by capture condition and MIDV-2019
      low light / strong distortion; from results/stage8_summary_test_rescored.json
  results/figures/stage9_before_after.png two test photos (MIDV-500 hand-held, MIDV-2019 low
      light): the raw photo, the card Tesseract reads after preprocessing, and what each reads

Run:  uv run python scripts/make_stage9_figures.py
"""
from __future__ import annotations

import json
import textwrap

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from docprep.cli import read_photo
from docprep.metrics import field_cer
from docprep.midv import MIDV500_DIR, MIDV2019_DIR, list_frames, load_template
from docprep.ocr import ocr
from docprep.paths import RESULTS_DIR

TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"
BEFORE, AFTER = "#f47230", "#257de0"          # categorical slots 2 and 1 (validated)


def results_chart() -> None:
    r = json.loads((RESULTS_DIR / "stage8_summary_test_rescored.json").read_text(encoding="utf-8"))
    m5 = r["sets"]["midv500"]["none"]["settings"]
    rows = [("MIDV-500 test, all conditions", m5["raw_full"]["overall"]["mean_cer"],
             m5["final"]["overall"]["mean_cer"])]
    for cond, label in (("table", "on a table"), ("keyboard", "on a keyboard"),
                        ("hand", "hand-held"), ("clutter", "cluttered background"),
                        ("partial", "partly out of frame")):
        rows.append((f"   {label}", m5["raw_full"]["by_condition"][cond]["mean_cer"],
                     m5["final"]["by_condition"][cond]["mean_cer"]))
    for key, label in (("low_light", "MIDV-2019 real low light"),
                       ("distorted", "MIDV-2019 strong distortion")):
        s = r["sets"]["midv2019"][key]["settings"]
        rows.append((label, s["raw_full"]["overall"]["mean_cer"], s["final"]["overall"]["mean_cer"]))

    fig, ax = plt.subplots(figsize=(8.6, 5.2), dpi=150)
    h = 0.36
    y = np.arange(len(rows))[::-1]
    for i, (label, before, after) in enumerate(rows):
        yy = y[i]
        ax.barh(yy + h / 2 + 0.01, before, h, color=BEFORE, edgecolor="white", linewidth=1)
        ax.barh(yy - h / 2 - 0.01, after, h, color=AFTER, edgecolor="white", linewidth=1)
        ax.text(before + 0.01, yy + h / 2, f"{before:.2f}", va="center", fontsize=8, color=TEXT)
        ax.text(after + 0.01, yy - h / 2, f"{after:.2f}", va="center", fontsize=8, color=TEXT)
    ax.set_yticks(y, [r[0] for r in rows], fontsize=9, color=TEXT)
    ax.set_xlim(0, 1.0)
    ax.set_xlabel("Mean field character error rate (lower is better)", fontsize=9, color=TEXT2)
    ax.xaxis.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.tick_params(axis="both", length=0, colors=TEXT2)
    ax.tick_params(axis="y", colors=TEXT)
    handles = [plt.Rectangle((0, 0), 1, 1, color=BEFORE), plt.Rectangle((0, 0), 1, 1, color=AFTER)]
    ax.legend(handles, ["Before: Tesseract on the raw photo", "After: this pipeline"],
              loc="lower right", frameon=False, fontsize=8)
    ax.set_title("Held-out test: field reading errors before and after preprocessing",
                 loc="left", fontsize=11, color=TEXT, pad=10)
    fig.text(0.01, 0.01, "14 document types never used for tuning; MIDV-500 3,858 fields, "
             "MIDV-2019 822 fields per condition. Source: results/stage8_summary_test_rescored.json",
             fontsize=7, color=TEXT2)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    out = RESULTS_DIR / "figures" / "stage9_results.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, facecolor="white")
    print("wrote", out)


def before_after(examples: list[tuple[str, str, str, str]]) -> None:
    fig, axes = plt.subplots(len(examples), 3, figsize=(13, 4.6 * len(examples)), dpi=130,
                             gridspec_kw={"width_ratios": [1.0, 1.35, 1.25]})
    for row, (root_name, doctype, frame, title) in enumerate(examples):
        root = MIDV500_DIR if root_name == "midv500" else MIDV2019_DIR
        ref = next(f for f in list_frames([doctype], root) if f.name == frame)
        img = ref.image()
        tpl = load_template(doctype)
        raw_text = ocr(img, psm=3, lang="eng")
        res = read_photo(img, [tpl])
        ax = axes[row, 0]
        ax.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
        ax.set_title(f"{title}\nraw photo ({img.shape[1]} x {img.shape[0]})", fontsize=9,
                     color=TEXT, loc="left")
        ax.axis("off")
        ax = axes[row, 1]
        ax.imshow(cv2.cvtColor(res["_"]["prepared"], cv2.COLOR_BGR2RGB))
        ax.set_title("after: located, straightened to 300 DPI, background divided",
                     fontsize=9, color=TEXT, loc="left")
        ax.axis("off")
        ax = axes[row, 2]
        ax.axis("off")
        words = " ".join(raw_text.split())
        lines = ["BEFORE: Tesseract on the raw photo (first words)",
                 *textwrap.wrap(words[:180] or "(nothing read)", 58), "",
                 "AFTER: field by field (truth -> read, CER)"]
        truth = {f.name: f.value for f in tpl.fields}
        for f in res["fields"][:9]:
            gt = truth[f["field"]]
            lines.append(f"{gt[:20]:20s} -> {f['text'][:20]:20s} {field_cer(f['text'], gt):.2f}")
        ax.text(0, 1, "\n".join(lines), va="top", ha="left", family="monospace", fontsize=7.6,
                color=TEXT, transform=ax.transAxes)
    fig.tight_layout()
    out = RESULTS_DIR / "figures" / "stage9_before_after.png"
    fig.savefig(out, facecolor="white")
    print("wrote", out)


if __name__ == "__main__":
    results_chart()
    before_after([("midv500", "16_deu_passport_new", "HS16_15",
                   "MIDV-500 test type, hand-held (Galaxy S3)"),
                  ("midv2019", "16_deu_passport_new", "LX16_15",
                   "MIDV-2019, real low light (iPhone XS Max)")])
