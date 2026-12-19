"""README hero figure: one held-out photo through the pipeline, before vs after.

    uv run python scripts/make_demo_figure.py        # -> docs/demo.png

Uses the strong-perspective Spanish ID from MIDV-2019 (DG21_15, a test-split type).
"""
from __future__ import annotations

import sys
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "space"))
from demo_core import run  # noqa: E402

from docprep.metrics import field_cer, normalize  # noqa: E402
from docprep.midv import load_template  # noqa: E402

PHOTO = REPO / "data/raw/midv2019/images/DG/DG21_15.tif"
DOCTYPE = "21_esp_id_old"
OUT = REPO / "docs" / "demo.png"
INK, MUTED, GOOD, BAD = "#1f2328", "#59636e", "#1a7f37", "#cf222e"


def main() -> None:
    photo = cv2.cvtColor(cv2.imread(str(PHOTO), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
    r = run(photo, DOCTYPE)
    truth = {f.name: f.value for f in load_template(DOCTYPE).fields}

    plt.rcParams.update({"font.family": "DejaVu Sans", "text.color": INK})
    fig = plt.figure(figsize=(14, 3.6), dpi=150)
    grid = fig.add_gridspec(1, 4, width_ratios=[1.0, 1.15, 1.15, 1.45], wspace=0.06)
    ov = r["overlay"]                       # crop the photo around the card, keep some context
    h, w = ov.shape[:2]
    ys, xs = (ov[..., 1] > 190) & (ov[..., 0] < 80) & (ov[..., 2] < 80), None
    rows_, cols_ = ys.any(1).nonzero()[0], ys.any(0).nonzero()[0]
    if len(rows_) and len(cols_):
        y0, y1, x0, x1 = rows_[0], rows_[-1], cols_[0], cols_[-1]
        my, mx = int((y1 - y0) * 0.6), int((x1 - x0) * 0.15)
        ov = ov[max(0, y0 - my):min(h, y1 + my), max(0, x0 - mx):min(w, x1 + mx)]
    panels = [(ov, "1. Phone photo, card found"),
              (r["rectified"], "2. Straightened to 300 DPI"),
              (r["prepared"], "3. Lighting evened out")]
    for i, (img, title) in enumerate(panels):
        ax = fig.add_subplot(grid[0, i])
        ax.imshow(img)
        ax.set_title(title, fontsize=11, loc="left", color=INK)
        ax.axis("off")
        ax.set_anchor("N")

    ax = fig.add_subplot(grid[0, 3])
    ax.axis("off")
    ax.set_title("4. Fields read by Tesseract", fontsize=11, loc="left", color=INK)
    raw = r["raw_text"]
    before = "no text found" if raw.startswith("(") else f"{len(raw.split())} words, mostly noise"
    ax.text(0, 0.95, f"Before (raw photo): {before}", fontsize=9.5, color=BAD,
            transform=ax.transAxes, va="top")
    ax.text(0, 0.86, "After:", fontsize=9.5, color=MUTED, transform=ax.transAxes, va="top")
    ax.text(0.47, 0.86, "true value", fontsize=9, color=MUTED, transform=ax.transAxes, va="top")
    exact = 0
    for k, (name, text, _conf, _src) in enumerate(r["rows"]):
        ok = normalize(text) == normalize(truth[name])
        exact += ok
        cer = field_cer(text, truth[name])
        y = 0.78 - k * 0.085
        ax.text(0, y, text.strip() or "(empty)", fontsize=9.5, family="DejaVu Sans Mono",
                color=GOOD if ok else INK, transform=ax.transAxes, va="top")
        ax.text(0.47, y, truth[name], fontsize=9.5, family="DejaVu Sans Mono",
                color=MUTED, transform=ax.transAxes, va="top")
        ax.text(1.0, y, "exact" if ok else f"CER {cer:.2f}", fontsize=8.5, ha="right",
                color=GOOD if ok else MUTED, transform=ax.transAxes, va="top")
    ax.text(0, 0.78 - len(r["rows"]) * 0.085 - 0.02,
            f"{exact}/{len(r['rows'])} fields exact. Card type never used for tuning.",
            fontsize=9, color=MUTED, transform=ax.transAxes, va="top")
    OUT.parent.mkdir(exist_ok=True)
    fig.savefig(OUT, bbox_inches="tight", facecolor="white")
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
