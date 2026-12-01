"""Loading MIDV-500 frames, corner annotations and field ground truth.

MIDV-500 layout (per document type):
    <doctype>/images/<COND>/<COND><id>_<frame>.tif
    <doctype>/ground_truth/<COND>/<COND><id>_<frame>.json   -> {"quad": [[x, y] * 4]}
Files under data/ are read-only: this module never writes there.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from numpy.typing import NDArray

from .paths import CONFIGS_DIR, SAMPLE_DIR


@dataclass(frozen=True)
class Frame:
    """One annotated camera frame."""

    image: NDArray[np.uint8]          # BGR, H x W x 3
    quad: NDArray[np.float32]         # 4 x 2, annotated card corners
    name: str


def frame_paths(doctype_dir: Path, frame_name: str) -> tuple[Path, Path]:
    """Return (image path, ground-truth json path) for a frame such as 'CA43_01'."""
    cond = frame_name[:2]
    return (doctype_dir / "images" / cond / f"{frame_name}.tif",
            doctype_dir / "ground_truth" / cond / f"{frame_name}.json")


def load_frame(doctype_dir: Path, frame_name: str) -> Frame:
    img_path, gt_path = frame_paths(doctype_dir, frame_name)
    image = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
    if image is None:
        raise FileNotFoundError(img_path)
    quad = np.asarray(json.loads(gt_path.read_text())["quad"], dtype=np.float32)
    return Frame(image=image, quad=quad, name=frame_name)


def load_sample() -> Frame:
    """The single MIDV-500 frame shipped with fcakyon/midv500 (Turkish ID, clutter, iPhone)."""
    return load_frame(SAMPLE_DIR / "43_tur_id", "CA43_01")


def load_sample_fields() -> dict[str, str]:
    """Field ground truth for the sample frame (transcribed from the specimen card)."""
    return json.loads((CONFIGS_DIR / "sample_fields.json").read_text(encoding="utf-8"))
