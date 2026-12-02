"""Stage 7: how each field crop is read by Tesseract.

Options (each can be switched on independently):
    whitelist  numeric/date fields are read with tessedit_char_whitelist = digits + . - /
               The field type is a property of the template slot (a birth-date box always holds
               a date). Here it is derived once per (document type, field) from the template's
               annotated value; in deployment it would be written in the template definition.
    psm13      --psm 13 (raw line: no layout analysis) instead of --psm 7 (single text line)
    nodict     LSTM dictionaries off (load_system_dawg=0, load_freq_dawg=0): names and ID numbers
               are not dictionary words
    scale<h>   resize the crop so the field box is h px tall (Tesseract's accuracy depends on
               text height)
    border     10 px white border around the crop
    ensemble   also read the gray variant with Tesseract's Leptonica adaptive Otsu
               (thresholding_method=1) and keep the reading with the higher mean word confidence
"""
from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np
from numpy.typing import NDArray

from .ocr import ocr_line
from .rectify import crop_field

NUMERIC_CHARS = "0123456789.-/"
CROP_PAD = 0.15                     # rectify.crop_field default


def field_type(value: str) -> str:
    """'numeric' if the value is digits with date / number separators, else 'text'."""
    v = value.strip()
    if v and any(c.isdigit() for c in v) and all(c.isdigit() or c in ".-/ " for c in v):
        return "numeric"
    return "text"


@dataclass(frozen=True)
class OcrOptions:
    whitelist: bool = False
    psm13: bool = False
    nodict: bool = False
    scale: int = 0                  # target field-box height in px; 0 = no rescaling
    border: bool = False
    ensemble: bool = False
    name: str = field(default="base", compare=False)

    def config(self, ftype: str) -> tuple[int, str]:
        extra = []
        if self.nodict:
            extra += ["-c load_system_dawg=0", "-c load_freq_dawg=0"]
        if self.whitelist and ftype == "numeric":
            extra.append(f"-c tessedit_char_whitelist={NUMERIC_CHARS}")
        return (13 if self.psm13 else 7), " ".join(extra)


def shape_crop(crop: NDArray[np.uint8], box_h: float, opts: OcrOptions) -> NDArray[np.uint8]:
    out = crop
    if opts.scale and box_h > 0:
        s = opts.scale / box_h
        if abs(s - 1.0) > 0.05:
            out = cv2.resize(out, None, fx=s, fy=s,
                             interpolation=cv2.INTER_CUBIC if s > 1 else cv2.INTER_AREA)
    if opts.border:
        out = cv2.copyMakeBorder(out, 10, 10, 10, 10, cv2.BORDER_CONSTANT,
                                 value=(255, 255, 255) if out.ndim == 3 else 255)
    return out


def read_field(color: NDArray[np.uint8], gray: NDArray[np.uint8], box: NDArray[np.float32],
               ftype: str, opts: OcrOptions, lang: str = "eng") -> tuple[str, float, str]:
    """(text, confidence, source) for one field box on the prepared card."""
    box_h = float(box[:, 1].max() - box[:, 1].min())
    psm, extra = opts.config(ftype)
    text, conf = ocr_line(shape_crop(crop_field(color, box, CROP_PAD), box_h, opts),
                          psm=psm, lang=lang, extra=extra)
    if not opts.ensemble:
        return text, conf, "color"
    t2, c2 = ocr_line(shape_crop(crop_field(gray, box, CROP_PAD), box_h, opts), psm=psm,
                      lang=lang, extra=(extra + " -c thresholding_method=1").strip())
    return (t2, c2, "lep_otsu") if c2 > conf else (text, conf, "color")


# Frozen in Stage 7 (docs/PROGRESS.md): raw-line mode + colour / Leptonica confidence ensemble.
FINAL_OPTIONS = OcrOptions(psm13=True, ensemble=True, name="final")
