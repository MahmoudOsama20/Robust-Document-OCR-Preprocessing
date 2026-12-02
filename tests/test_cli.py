from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np

from docprep.cli import main, read_photo
from docprep.midv import load_template


def _fake_templates(root: Path) -> None:
    dt = "99_xx_id"
    (root / dt / "images").mkdir(parents=True)
    (root / dt / "ground_truth").mkdir(parents=True)
    rng = np.random.default_rng(0)
    tpl = (rng.integers(150, 255, (540, 856, 3))).astype(np.uint8)
    cv2.imwrite(str(root / dt / "images" / f"{dt}.tif"), tpl)
    gt = {"field01": {"quad": [[100, 100], [300, 100], [300, 130], [100, 130]], "value": "ABC"}}
    (root / dt / "ground_truth" / f"{dt}.json").write_text(json.dumps(gt))


def test_doctypes_lists_templates(tmp_path: Path, capsys) -> None:  # type: ignore[no-untyped-def]
    _fake_templates(tmp_path)
    assert main(["--templates", str(tmp_path), "doctypes"]) == 0
    assert capsys.readouterr().out.strip() == "99_xx_id"


def test_read_reports_not_found_on_blank_photo(tmp_path: Path) -> None:
    _fake_templates(tmp_path)
    tpl = load_template("99_xx_id", tmp_path)
    res = read_photo(np.zeros((600, 800, 3), np.uint8), [tpl])
    assert res["located"] is False


def test_read_unknown_doctype_exits(tmp_path: Path) -> None:
    _fake_templates(tmp_path)
    img = tmp_path / "x.png"
    cv2.imwrite(str(img), np.zeros((50, 50, 3), np.uint8))
    try:
        main(["--templates", str(tmp_path), "read", str(img), "--doctype", "nope"])
    except SystemExit as e:
        assert "unknown document type" in str(e)
    else:
        raise AssertionError("expected SystemExit")


def test_read_missing_file_returns_1(tmp_path: Path, capsys) -> None:  # type: ignore[no-untyped-def]
    _fake_templates(tmp_path)
    rc = main(["--templates", str(tmp_path), "read", str(tmp_path / "nope.jpg"), "--doctype", "99_xx_id"])
    assert rc == 1 and "no such file" in capsys.readouterr().err
