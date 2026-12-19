from __future__ import annotations

import json
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "space"))
import demo_core  # noqa: E402


def _fake_templates(root: Path) -> None:
    dt = "99_xx_id"
    (root / dt / "images").mkdir(parents=True)
    (root / dt / "ground_truth").mkdir(parents=True)
    tpl = np.random.default_rng(0).integers(150, 255, (540, 856, 3)).astype(np.uint8)
    cv2.imwrite(str(root / dt / "images" / f"{dt}.tif"), tpl)
    gt = {"field01": {"quad": [[100, 100], [300, 100], [300, 130], [100, 130]], "value": "ABC"}}
    (root / dt / "ground_truth" / f"{dt}.json").write_text(json.dumps(gt))


def test_run_without_photo_asks_for_one() -> None:
    r = demo_core.run(None, "99_xx_id")
    assert r["rows"] == [] and "Upload" in r["summary"]


def test_run_reports_not_found(tmp_path: Path, monkeypatch) -> None:  # type: ignore[no-untyped-def]
    _fake_templates(tmp_path)
    monkeypatch.setattr(demo_core, "TEMPLATES", tmp_path)
    demo_core.doctypes.cache_clear()
    assert demo_core.doctypes() == ["99_xx_id"]
    r = demo_core.run(np.zeros((400, 300, 3), np.uint8), "99_xx_id", with_raw=False)
    assert "not found" in r["summary"] and r["rectified"] is None
    demo_core.doctypes.cache_clear()


def test_raw_tesseract_on_blank_image() -> None:
    assert demo_core.raw_tesseract(np.full((200, 300, 3), 255, np.uint8)).startswith("(")
