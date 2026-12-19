"""docprep demo: read a phone photo of an ID card with the frozen pipeline.

Runs from the repo:   uv run --with gradio python space/app.py
or as a container on Railway (bundle + Dockerfile built by scripts/build_space.py).
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
if not (HERE / "docprep").is_dir():               # running from the repo, not the bundle
    sys.path.insert(0, str(HERE.parent / "src"))
sys.path.insert(0, str(HERE))

import gradio as gr  # noqa: E402

from demo_core import LOW_MEMORY, choices, run  # noqa: E402

REPO = "https://github.com/MahmoudOsama20/Robust-Document-OCR-Preprocessing"
EXAMPLES = [  # file in examples/, document type, what it shows
    ("deu_id_hand.jpg", "15_deu_id_old", "German ID, held in hand"),
    ("fin_id_keyboard.jpg", "24_fin_id", "Finnish ID on a keyboard"),
    ("esp_id_distorted.jpg", "21_esp_id_old", "Spanish ID, strong perspective (MIDV-2019)"),
    ("chl_id_clutter.jpg", "07_chl_id", "Chilean ID on a cluttered table"),
    ("deu_passport_table.jpg", "16_deu_passport_new", "German passport page"),
    ("fin_id_lowlight.jpg", "24_fin_id", "Finnish ID in very low light (MIDV-2019, hard)"),
]

INTRO = f"""
# Robust ID-card OCR preprocessing
Phone photos of ID cards are rotated, in perspective, dim or shadowed, and Tesseract reads
them badly. This pipeline **finds the card, straightens it to 300 DPI, evens out the lighting,
removes noise only when there is noise, and reads each field**. On card types it never saw while
being tuned, it cuts the field character error rate from **0.636 to 0.329** (MIDV-500 test split).

Pick an example below or upload your own photo of one of the 50 MIDV-500 document types.
Code, evaluation and the reasoning behind every choice: [GitHub]({REPO}).
"""

FOOTER = """
**Data.** Example photos and blank templates come from MIDV-500 and MIDV-2019 (Smart Engines).
Their source document images are public-domain or openly licensed specimens with attribution
listed in the datasets' documentation; all people shown are fictional specimen holders.
**Privacy.** Do not upload real identity documents: this is a public demo.
"""


def _process(photo, doctype, show_raw):  # type: ignore[no-untyped-def]
    r = run(photo, doctype, with_raw=show_raw)
    return (r["summary"], r["overlay"], r["rectified"], r["prepared"], r["rows"],
            r["raw_text"] if show_raw else "(not run)")


with gr.Blocks(title="docprep: robust ID-card OCR") as demo:
    gr.Markdown(INTRO)
    with gr.Row():
        with gr.Column(scale=1):
            photo = gr.Image(type="numpy", label="Photo of an ID card", height=420)
            doctype = gr.Dropdown(choices(), value="15_deu_id_old",
                                  label="Document type")
            show_raw = gr.Checkbox(True, label="Also run Tesseract on the raw photo (the 'before')")
            go = gr.Button("Read the card", variant="primary")
        with gr.Column(scale=2):
            summary = gr.Markdown()
            with gr.Row():
                overlay = gr.Image(label="1. Card found", height=300)
                rectified = gr.Image(label="2. Straightened", height=300)
                prepared = gr.Image(label="3. Cleaned (Tesseract input)", height=300)
    fields = gr.Dataframe(headers=["field", "read", "expected", "ok", "conf", "reading"],
                          label="After: fields read from the cleaned card "
                                "(expected = the specimen's printed value)",
                          interactive=False, wrap=False,
                          column_widths=["8%", "30%", "30%", "5%", "7%", "20%"])
    raw = gr.Textbox(label="Before: Tesseract on the raw photo", lines=4, max_lines=10)
    outputs = [summary, overlay, rectified, prepared, fields, raw]
    examples_dir = HERE / "examples"
    present = [(n, d, c) for n, d, c in EXAMPLES if (examples_dir / n).is_file()]
    if present:
        gr.Examples([[str(examples_dir / n), d, True] for n, d, _ in present],
                    inputs=[photo, doctype, show_raw], outputs=outputs, fn=_process,
                    example_labels=[c for _, _, c in present], cache_examples=False,
                    run_on_click=True, label="Examples (card types held out from tuning)")
    go.click(_process, inputs=[photo, doctype, show_raw], outputs=outputs)
    gr.Markdown(FOOTER)

if __name__ == "__main__":
    demo.queue(default_concurrency_limit=1 if LOW_MEMORY else 2).launch(
        server_name=os.environ.get("HOST", "127.0.0.1"),
        server_port=int(os.environ.get("PORT", 7860)))
