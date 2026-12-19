from __future__ import annotations

import json
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import pack_for_kaggle as pk

from docprep.midv import FrameRef, load_template

DT = "99_xx_id"
TPL_W, TPL_H = 856, 540


def _make_dataset(root: Path) -> FrameRef:
    rng = np.random.default_rng(1)
    tpl = cv2.GaussianBlur(rng.integers(0, 255, (TPL_H, TPL_W, 3)).astype(np.uint8), (0, 0), 2.0)
    tpl = cv2.addWeighted(tpl, 1.5, np.full_like(tpl, 60), 0.5, 0)
    for i in range(60):                                   # blobs and strokes: keypoints
        cv2.circle(tpl, (int(rng.integers(0, TPL_W)), int(rng.integers(0, TPL_H))),
                   int(rng.integers(5, 25)), tuple(int(v) for v in rng.integers(0, 255, 3)), -1)
    cv2.putText(tpl, "ABC 123", (110, 125), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 0, 0), 3)
    (root / DT / "images" / "CA").mkdir(parents=True)
    (root / DT / "ground_truth" / "CA").mkdir(parents=True)
    cv2.imwrite(str(root / DT / "images" / f"{DT}.tif"), tpl)
    gt = {"f1": {"quad": [[100, 80], [330, 80], [330, 140], [100, 140]], "value": "ABC 123"},
          "f2": {"quad": [[100, 200], [300, 200], [300, 240], [100, 240]], "value": "*"}}
    (root / DT / "ground_truth" / f"{DT}.json").write_text(json.dumps(gt))
    quad = np.float32([[300, 400], [900, 380], [930, 780], [320, 800]])      # card in a 1080x1920 frame
    m = cv2.getPerspectiveTransform(np.float32([[0, 0], [TPL_W, 0], [TPL_W, TPL_H], [0, TPL_H]]), quad)
    photo = np.full((1920, 1080, 3), 90, np.uint8)
    warped = cv2.warpPerspective(tpl, m, (1080, 1920))
    mask = cv2.warpPerspective(np.full((TPL_H, TPL_W), 255, np.uint8), m, (1080, 1920)) > 0
    photo[mask] = warped[mask]
    img = root / DT / "images" / "CA" / "CA99_15.tif"
    cv2.imwrite(str(img), photo)
    gtp = root / DT / "ground_truth" / "CA" / "CA99_15.json"
    gtp.write_text(json.dumps({"quad": quad.tolist()}))
    return FrameRef(DT, img, gtp)


@pytest.fixture()
def packed(tmp_path: Path, monkeypatch) -> tuple[dict, Path]:  # type: ignore[no-untyped-def]
    ref = _make_dataset(tmp_path / "data")
    monkeypatch.setattr(pk, "load_template", lambda dt: load_template(dt, tmp_path / "data"))
    out = tmp_path / "out"
    rec = pk.pack_frame(ref, "test", out, 90, 1920)
    return rec, out


def test_packed_frame_has_cards_and_only_scoreable_fields(packed) -> None:  # type: ignore[no-untyped-def]
    rec, out = packed
    assert rec["located"] == 1
    assert [f["name"] for f in rec["fields"]] == ["f1"]          # the "*" placeholder is dropped
    for key in ("raw", "card_raw", "card_prep", "card_gray"):
        assert (out / rec[key]).exists()
    w, h = rec["card_size"]
    assert (w, h) == (1011, 638)
    assert cv2.imread(str(out / rec["card_prep"])).shape[:2] == (h, w)
    assert cv2.imread(str(out / rec["card_gray"]), cv2.IMREAD_UNCHANGED).ndim == 2


def test_box_lands_on_the_text(packed) -> None:  # type: ignore[no-untyped-def]
    rec, out = packed
    box = np.asarray(rec["fields"][0]["box"])
    card = cv2.imread(str(out / rec["card_raw"]), cv2.IMREAD_GRAYSCALE)
    x0, y0 = box.min(0).astype(int)
    x1, y1 = box.max(0).astype(int)
    assert card[y0:y1, x0:x1].min() < 60            # the black "ABC 123" text is inside the box


def test_unlocated_frame_is_recorded_without_cards(tmp_path: Path, monkeypatch) -> None:  # type: ignore[no-untyped-def]
    ref = _make_dataset(tmp_path / "data")
    cv2.imwrite(str(ref.image_path), np.full((1920, 1080, 3), 128, np.uint8))
    monkeypatch.setattr(pk, "load_template", lambda dt: load_template(dt, tmp_path / "data"))
    rec = pk.pack_frame(ref, "test", tmp_path / "out", 90, 1920)
    assert rec["located"] == 0 and rec["quad"] is None
    assert (tmp_path / "out" / rec["raw"]).exists() and "card_prep" not in rec


def test_raw_photo_is_shrunk_and_scale_recorded(tmp_path: Path, monkeypatch) -> None:  # type: ignore[no-untyped-def]
    ref = _make_dataset(tmp_path / "data")
    monkeypatch.setattr(pk, "load_template", lambda dt: load_template(dt, tmp_path / "data"))
    rec = pk.pack_frame(ref, "test", tmp_path / "out", 90, 960)
    assert rec["raw_size"] == [540, 960] and rec["raw_scale"] == 0.5


def test_verify_accepts_a_good_pack_and_flags_a_missing_file(packed) -> None:  # type: ignore[no-untyped-def]
    rec, out = packed
    (out / "frames.jsonl").write_text(json.dumps(rec) + "\n")
    assert pk.verify(out) == 0
    (out / rec["card_prep"]).unlink()
    assert pk.verify(out) == 1
