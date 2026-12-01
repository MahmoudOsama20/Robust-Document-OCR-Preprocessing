"""Thin Tesseract wrapper. On Windows set TESSERACT_CMD if tesseract.exe is not on PATH."""
from __future__ import annotations

import os
import re
from pathlib import Path

import numpy as np
import pytesseract
from numpy.typing import NDArray

DEFAULT_LANG = "tur+eng"

_cmd = os.environ.get("TESSERACT_CMD")
if _cmd:
    pytesseract.pytesseract.tesseract_cmd = _cmd
elif (win := Path("C:/Program Files/Tesseract-OCR/tesseract.exe")).exists():
    pytesseract.pytesseract.tesseract_cmd = str(win)


def tesseract_version() -> str:
    return str(pytesseract.get_tesseract_version())


def ocr(image: NDArray[np.uint8], psm: int = 11, lang: str = DEFAULT_LANG) -> str:
    """psm 3 = automatic page layout (Tesseract default); psm 11 = sparse text."""
    return pytesseract.image_to_string(image, lang=lang, config=f"--oem 1 --psm {psm}")


def ocr_line(image: NDArray[np.uint8], psm: int = 7, lang: str = "eng",
             extra: str = "") -> tuple[str, float]:
    """Text and mean word confidence (0-100, -1 if no words) for a single-line field crop.

    `extra` is appended to the Tesseract config, e.g. "-c thresholding_method=2".
    """
    d = pytesseract.image_to_data(image, lang=lang, config=f"--oem 1 --psm {psm} {extra}".strip(),
                                  output_type=pytesseract.Output.DICT)
    words = [(w, float(c)) for w, c in zip(d["text"], d["conf"])
             if str(w).strip() and float(c) >= 0]
    if not words:
        return "", -1.0
    return " ".join(w for w, _ in words), sum(c for _, c in words) / len(words)


def tesseract_langs() -> list[str]:
    return list(pytesseract.get_languages(config=""))


def osd_rotation(image: NDArray[np.uint8], min_conf: float = 1.5) -> int | None:
    """Clockwise degrees (0/90/180/270) Tesseract OSD says to rotate, or None if unsure."""
    try:
        out = pytesseract.image_to_osd(image, config="--psm 0")
    except pytesseract.TesseractError:
        return None
    rot = re.search(r"Rotate: (\d+)", out)
    conf = re.search(r"Orientation confidence: ([\d.]+)", out)
    if not rot or not conf or float(conf.group(1)) < min_conf:
        return None
    return int(rot.group(1))
