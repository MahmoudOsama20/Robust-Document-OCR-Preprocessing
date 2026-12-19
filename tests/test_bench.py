from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import pack_for_kaggle as pk
from test_pack import _make_dataset

from docprep import bench
from docprep.midv import load_template


@pytest.fixture()
def pack(tmp_path: Path, monkeypatch) -> tuple[Path, list[dict]]:  # type: ignore[no-untyped-def]
    ref = _make_dataset(tmp_path / "data")
    monkeypatch.setattr(pk, "load_template", lambda dt: load_template(dt, tmp_path / "data"))
    out = tmp_path / "pack"
    rec = pk.pack_frame(ref, "test", out, 92, 1920)
    (out / "frames.jsonl").write_text(json.dumps(rec) + "\n")
    return out, bench.load_frames(out, ["test"])


def test_load_frames_filters_by_set(pack) -> None:  # type: ignore[no-untyped-def]
    root, frames = pack
    assert len(frames) == 1 and bench.load_frames(root, ["dev"]) == []


def test_run_settings_scores_every_setting_on_the_same_fields(pack) -> None:  # type: ignore[no-untyped-def]
    root, frames = pack
    perfect = bench.Setting("perfect", lambda c, b, t: ("ABC 123", 99.0), ("card_raw",))
    empty = bench.Setting("empty", lambda c, b, t: ("", -1.0), ("card_raw",))
    rows = bench.run_settings(root, frames, [perfect, empty], warmup=1)
    assert [(r["setting"], r["cer"]) for r in rows] == [("perfect", 0.0), ("empty", 1.0)]
    assert rows[0]["t_read"] is not None and rows[0]["exact"] == 1


def test_unlocated_frame_scores_one_and_has_no_time(pack) -> None:  # type: ignore[no-untyped-def]
    root, frames = pack
    frames[0] = {**frames[0], "located": 0}
    s = bench.Setting("perfect", lambda c, b, t: ("ABC 123", 99.0), ("card_raw",))
    rows = bench.run_settings(root, frames, [s], warmup=0)
    assert rows[0]["cer"] == 1.0 and rows[0]["t_read"] is None


def test_crop_reader_passes_the_field_crop(pack) -> None:  # type: ignore[no-untyped-def]
    root, frames = pack
    seen: list[tuple[int, ...]] = []

    def read(img: np.ndarray) -> tuple[str, float]:
        seen.append(img.shape)
        return "ABC 123", 1.0

    s = bench.Setting("x:card_prep", bench.crop_reader(read, "card_prep"), ("card_prep",))
    bench.run_settings(root, frames, [s], warmup=0)
    assert seen and seen[0][0] < 100 and seen[0][1] > seen[0][0]    # a wide, short line crop


def test_effect_label_follows_the_pre_declared_rule() -> None:
    assert bench.effect_label([-0.2, -0.1]) == "helps"
    assert bench.effect_label([0.01, 0.2]) == "hurts"
    assert bench.effect_label([-0.05, 0.02]) == "not distinguishable from zero"


def _rows(setting: str, cers: list[float]) -> list[dict]:
    return [{"setting": setting, "cer": c, "exact": int(c == 0), "clip": f"t/{i % 3}",
             "doctype": "d", "frame": f"f{i}", "field": "a", "t_read": 0.01 * (i + 1)}
            for i, c in enumerate(cers)]


def test_summarise_pairs_prepared_against_raw() -> None:
    rows = _rows("e:card_prep", [0.1, 0.1, 0.2, 0.0, 0.1, 0.1]) + \
        _rows("e:card_raw", [0.6, 0.5, 0.7, 0.4, 0.6, 0.5])
    s = bench.summarise(rows, [("e:card_prep", "e:card_raw")])
    e = s["effects"]["e:card_prep - e:card_raw"]
    assert e["mean_diff"] < -0.3 and e["verdict"] == "helps"
    assert s["timing"]["e:card_raw"]["median_ms"] > 0


def test_compare_to_reference(tmp_path: Path) -> None:
    ref = tmp_path / "ref.csv"
    with ref.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=["setting", "doctype", "gt", "cer"])
        w.writeheader()
        for c in (0.1, 0.2, 0.3):
            w.writerow({"setting": "final", "doctype": "d", "gt": "ABC", "cer": c})
        w.writerow({"setting": "final", "doctype": "d", "gt": "*", "cer": 1.0})   # placeholder
        w.writerow({"setting": "final", "doctype": "other", "gt": "ABC", "cer": 1.0})
    rows = _rows("t:final", [0.1, 0.2, 0.3, 0.2, 0.2, 0.2])
    out = bench.compare_to_reference(rows, ref, {"t:final": "final"})
    assert out["t:final"]["stage8"] == 0.2 and out["t:final"]["n_stage8"] == 3
    assert out["t:final"]["inside_ci"] is True


def test_tesseract_settings_run_on_a_card(pack) -> None:  # type: ignore[no-untyped-def]
    root, frames = pack
    rows = bench.run_settings(root, frames, bench.tesseract_settings(), warmup=0)
    assert {r["setting"] for r in rows} == {"tesseract:card_raw", "tesseract:card_prep",
                                            "tesseract:final"}
    assert all(0.0 <= r["cer"] <= 1.0 for r in rows)


def test_write_then_read_rows_round_trips(tmp_path: Path) -> None:
    rows = [{"set": "dev", "setting": "e:card_raw", "doctype": "d", "frame": "f", "clip": "d/CA",
             "condition": "table", "device": "iphone5", "located": 1, "field": "a", "ftype": "text",
             "gt": "ABC", "pred": "ABD", "cer": 0.3333, "exact": 0, "conf": 0.9, "t_read": 0.0123},
            {"set": "dev", "setting": "e:card_raw", "doctype": "d", "frame": "g", "clip": "d/CA",
             "condition": "table", "device": "iphone5", "located": 0, "field": "a", "ftype": None,
             "gt": "ABC", "pred": "", "cer": 1.0, "exact": 0, "conf": -1.0, "t_read": None}]
    bench.write_rows(tmp_path / "r.csv", rows)
    back = bench.read_rows(tmp_path / "r.csv")
    assert back[0]["cer"] == 0.3333 and back[0]["t_read"] == 0.0123 and back[0]["located"] == 1
    assert back[1]["t_read"] is None and back[1]["exact"] == 0
