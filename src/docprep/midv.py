"""MIDV-500 frame subsample (data/raw/midv500), templates, field ground truth and splits.

Layout written by scripts/stage2_download.py:
    <doctype>/images/<doctype>.tif                      blank template (defines template coords)
    <doctype>/ground_truth/<doctype>.json               fields: {name: {quad, value}} in template coords
    <doctype>/images/<CD>/<CD><nn>_<ff>.tif             camera frame, 1080 x 1920
    <doctype>/ground_truth/<CD>/<CD><nn>_<ff>.json      {"quad": 4 corners of the document}

<CD> = capture condition (T table, K keyboard, H hand, P partial, C clutter) + device
(A = Apple iPhone 5, S = Samsung Galaxy S3). The frame quad is ordered top-left, top-right,
bottom-right, bottom-left *of the document* (not of the image), so it maps the template
corners to the frame even when the card is upside down or sideways.
"""
from __future__ import annotations

import json
import unicodedata
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
from numpy.typing import NDArray

from .paths import CONFIGS_DIR, RAW_DIR

MIDV500_DIR: Path = RAW_DIR / "midv500"
MIDV2019_DIR: Path = RAW_DIR / "midv2019"   # frames only; templates come from MIDV-500
SPLITS_PATH: Path = CONFIGS_DIR / "splits.json"
CONDITIONS: dict[str, str] = {"T": "table", "K": "keyboard", "H": "hand",
                              "P": "partial", "C": "clutter",
                              # MIDV-2019 (Bulatov et al., 2019): 2160 x 3840 frames
                              "D": "distorted", "L": "low_light"}
DEVICES: dict[str, str] = {"A": "iphone5", "S": "galaxy_s3",
                           "G": "galaxy_s10", "X": "iphone_xs_max"}

# ISO/IEC 7810 physical sizes (mm) and the 300 DPI canvas used for rectification
ID1_MM: tuple[float, float] = (85.60, 53.98)
ID3_MM: tuple[float, float] = (125.0, 88.0)
TARGET_DPI: float = 300.0


def is_latin(text: str) -> bool:
    """True if every letter is Latin script (digits, punctuation and spaces are neutral)."""
    for ch in text:
        if ch.isalpha() and "LATIN" not in unicodedata.name(ch, ""):
            return False
    return True


@dataclass(frozen=True)
class Field:
    name: str
    quad: NDArray[np.float32]      # 4 x 2 in template pixel coordinates
    value: str

    @property
    def latin(self) -> bool:
        return is_latin(self.value)

    @property
    def scoreable(self) -> bool:
        """Latin-script text with at least one letter or digit. Excludes placeholders such as
        "*" (MIDV-500's stand-in for non-Latin text) and a lone "-" (empty-field marker);
        found after the Stage 8 test run, see docs/PROGRESS.md."""
        return self.latin and any(c.isalnum() for c in self.value)


@dataclass(frozen=True)
class Template:
    doctype: str
    width: int                     # template image size, pixels
    height: int
    fields: tuple[Field, ...]      # text fields only (photo / signature dropped)
    root: Path = MIDV500_DIR       # folder the template was loaded from

    @property
    def format(self) -> str:
        """'ID1' (bank-card size) or 'ID3' (passport page), by nearest aspect ratio."""
        a = self.width / self.height
        d1 = abs(np.log(a / (ID1_MM[0] / ID1_MM[1])))
        d3 = abs(np.log(a / (ID3_MM[0] / ID3_MM[1])))
        return "ID1" if d1 <= d3 else "ID3"

    def canvas_size(self, dpi: float = TARGET_DPI) -> tuple[int, int]:
        """(w, h) in pixels of the physical document at `dpi`."""
        mm_w, mm_h = ID1_MM if self.format == "ID1" else ID3_MM
        return round(mm_w / 25.4 * dpi), round(mm_h / 25.4 * dpi)

    @property
    def quad(self) -> NDArray[np.float32]:
        w, h = self.width, self.height
        return np.array([[0, 0], [w, 0], [w, h], [0, h]], np.float32)


@lru_cache(maxsize=None)
def load_template(doctype: str, root: Path = MIDV500_DIR) -> Template:
    img_path = root / doctype / "images" / f"{doctype}.tif"
    img = cv2.imread(str(img_path), cv2.IMREAD_UNCHANGED)
    if img is None:
        raise FileNotFoundError(img_path)
    gt = json.loads((root / doctype / "ground_truth" / f"{doctype}.json")
                    .read_text(encoding="utf-8"))
    fields = tuple(Field(name, np.asarray(v["quad"], np.float32), str(v["value"]))
                   for name, v in sorted(gt.items()) if "value" in v)
    return Template(doctype, img.shape[1], img.shape[0], fields, root)


@dataclass(frozen=True)
class FrameRef:
    doctype: str
    image_path: Path
    gt_path: Path

    @property
    def name(self) -> str:          # e.g. "CA01_05"
        return self.image_path.stem

    @property
    def clip(self) -> str:          # e.g. "01_alb_id/CA"; frames in a clip are correlated
        return f"{self.doctype}/{self.name[:2]}"

    @property
    def condition(self) -> str:
        return CONDITIONS[self.name[0]]

    @property
    def device(self) -> str:
        return DEVICES[self.name[1]]

    def quad(self) -> NDArray[np.float32]:
        return np.asarray(json.loads(self.gt_path.read_text())["quad"], np.float32)

    def image(self) -> NDArray[np.uint8]:
        img = cv2.imread(str(self.image_path), cv2.IMREAD_COLOR)
        if img is None:
            raise FileNotFoundError(self.image_path)
        return img


def list_doctypes(root: Path = MIDV500_DIR) -> list[str]:
    return sorted(p.parent.parent.name for p in root.glob("*/ground_truth/*.json")
                  if p.stem == p.parent.parent.name)


def list_frames(doctypes: list[str], root: Path = MIDV500_DIR) -> list[FrameRef]:
    """Frames with corner ground truth, for the given document types.

    Two layouts are read: MIDV-500 keeps each type in its own folder
    (<root>/<doctype>/images/<CD>/...), while the MIDV-2019 zips unpack into shared folders
    (<root>/images/<CD>/<CD><nn>_<ff>.tif), where <nn> is the type number (e.g. 02).
    """
    out: list[FrameRef] = []
    for dt in doctypes:
        per_type = root / dt / "images"
        if per_type.is_dir():
            imgs = [(p, root / dt / "ground_truth" / p.parent.name / f"{p.stem}.json")
                    for p in sorted(per_type.glob("*/*.tif"))]
        else:
            num = dt.split("_")[0]
            imgs = [(p, root / "ground_truth" / p.parent.name / f"{p.stem}.json")
                    for p in sorted((root / "images").glob(f"*/??{num}_*.tif"))]
        out += [FrameRef(dt, img, gt) for img, gt in imgs if gt.exists()]
    return out


def load_splits(path: Path = SPLITS_PATH) -> dict[str, list[str]]:
    data = json.loads(path.read_text(encoding="utf-8"))
    return {"dev": list(data["dev"]), "test": list(data["test"])}
