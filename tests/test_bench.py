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


def test_boxes_to_text_reads_lines_top_to_bottom_left_to_right() -> None:
    items = [(200, 12, 260, 32, "B"), (10, 10, 60, 30, "A"), (12, 60, 80, 80, "C"),
             (90, 62, 150, 82, "D")]
    assert bench.boxes_to_text(items) == "A B\nC D"
    assert bench.boxes_to_text([]) == ""


def test_page_cer_is_best_substring_and_capped() -> None:
    assert bench.page_cer("NAME: ANNA SMITH BORN 1990", "Anna Smith") == 0.0
    assert bench.page_cer("ANNA SMYTH", "Anna Smith") == pytest.approx(0.1)
    assert bench.page_cer("", "Anna") == 1.0
    assert bench.page_cer("anything", "  ") == 0.0        # nothing in the ground truth


def test_run_page_settings_scores_raw_and_card_and_times_once_per_image(pack) -> None:  # type: ignore[no-untyped-def]
    root, frames = pack
    seen: list[tuple[int, ...]] = []

    def read(img: np.ndarray) -> str:
        seen.append(img.shape)
        return "ABC 123 and more text"

    raw = bench.PageSetting("e:raw", "raw", read)
    prep = bench.PageSetting("e:card_prep", "card_prep", read)
    rows = bench.run_page_settings(root, frames, [raw, prep], warmup=0)
    assert {r["cer"] for r in rows} == {0.0}
    timed = [r for r in rows if r["t_read"] is not None]
    assert len(timed) == 2 and {r["setting"] for r in timed} == {"e:raw", "e:card_prep"}
    assert seen[0] != seen[1]                              # the photo and the card differ in size


def test_page_card_setting_scores_one_on_an_unlocated_frame_raw_still_reads(pack) -> None:  # type: ignore[no-untyped-def]
    root, frames = pack
    frames[0] = {**frames[0], "located": 0}
    read = lambda img: "ABC 123"
    rows = bench.run_page_settings(root, frames, [bench.PageSetting("e:raw", "raw", read),
                                                  bench.PageSetting("e:card_prep", "card_prep", read)],
                                   warmup=0)
    by = {r["setting"]: r for r in rows}
    assert by["e:raw"]["cer"] == 0.0 and by["e:card_prep"]["cer"] == 1.0
    assert by["e:card_prep"]["t_read"] is None


def test_page_rows_round_trip_through_summarise(pack) -> None:  # type: ignore[no-untyped-def]
    root, frames = pack
    rows = bench.run_page_settings(root, frames, [bench.PageSetting("e:raw", "raw", lambda i: ""),
                                                  bench.PageSetting("e:card_prep", "card_prep",
                                                                    lambda i: "ABC 123")], warmup=0)
    s = bench.summarise(rows, [("e:card_prep", "e:raw")])
    assert s["effects"]["e:card_prep - e:raw"]["mean_diff"] == -1.0


def test_null_control_scores_against_another_document_types_text(pack) -> None:  # type: ignore[no-untyped-def]
    root, frames = pack
    other = {**frames[0], "id": "test/other", "doctype": "99_other", "frame": "o1",
             "fields": [{"name": "z", "gt": "ZZZ", "ftype": "text", "box": None}]}
    both = [frames[0], other]
    texts: dict[tuple[str, str], str] = {}
    s = bench.PageSetting("e:raw", "raw", lambda img: "ABC 123")
    bench.run_page_settings(root, both, [s], warmup=0, texts=texts)
    assert texts[("e:raw", frames[0]["id"])] == "ABC 123" and len(texts) == 2
    texts[("e:raw", "test/other")] = "ZZZ"
    null = bench.null_control_rows(both, texts)
    by_frame = {r["frame"]: r for r in null}
    assert {r["setting"] for r in null} == {"e:raw:null"}
    assert by_frame["o1"]["cer"] == 1.0                # "ZZZ" against the first card's text
    assert by_frame[frames[0]["frame"]]["cer"] > 0.0   # first card's fields against "ZZZ"


def test_null_control_leaves_out_frames_where_the_card_was_not_found(pack) -> None:  # type: ignore[no-untyped-def]
    _, frames = pack
    gone = {**frames[0], "id": "test/gone", "doctype": "98_gone", "frame": "g1", "located": 0,
            "fields": [{"name": "z", "gt": "ABC 123", "ftype": "text", "box": None}]}
    other = {**frames[0], "id": "test/other", "doctype": "99_other", "frame": "o1"}
    both = [frames[0], gone, other]
    texts = {("e:card", f["id"]): "ABC 123" if f["located"] else "" for f in both}
    null = bench.null_control_rows(both, texts)
    assert {r["frame"] for r in null} == {frames[0]["frame"], "o1"}     # 'g1' is neither scored ...
    assert all(r["cer"] == 0.0 for r in null)                            # ... nor used as a partner


def test_page_rows_from_texts_matches_run_page_settings(pack) -> None:  # type: ignore[no-untyped-def]
    root, frames = pack
    texts: dict[tuple[str, str], str] = {}
    live = bench.run_page_settings(root, frames, [bench.PageSetting("e:raw", "raw", lambda i: "ABC 123"),
                                                  bench.PageSetting("e:card_prep", "card_prep", lambda i: "ABC 12")],
                                   warmup=0, texts=texts)
    again = bench.page_rows_from_texts(frames, {"e:raw": "raw", "e:card_prep": "card_prep"}, texts)
    strip = lambda rs: [{k: v for k, v in r.items() if k != "t_read"} for r in rs]
    assert strip(live) == strip(again) and all(r["t_read"] is None for r in again)


def test_page_rows_from_texts_scores_unlocated_cards_one_and_flags_missing_text(pack) -> None:  # type: ignore[no-untyped-def]
    _, frames = pack
    gone = [{**frames[0], "located": 0}]
    rows = bench.page_rows_from_texts(gone, {"e:card_raw": "card_raw"}, {})
    assert {r["cer"] for r in rows} == {1.0}
    with pytest.raises(KeyError):
        bench.page_rows_from_texts(frames, {"e:raw": "raw"}, {})


def test_choose_prompt_averages_inputs_and_breaks_ties_by_order() -> None:
    def rows(setting: str, cers: list[float]) -> list[dict]:
        return [{"setting": setting, "cer": c} for c in cers]
    r = rows("P1:raw", [0.5, 0.5]) + rows("P1:card_raw", [0.1, 0.1]) + \
        rows("P2:raw", [0.2, 0.2]) + rows("P2:card_raw", [0.3, 0.3]) + \
        rows("P3:raw", [0.2, 0.2]) + rows("P3:card_raw", [0.3, 0.3])
    c = bench.choose_prompt(r, ["P1", "P2", "P3"])
    assert c["scores"] == {"P1": 0.3, "P2": 0.25, "P3": 0.25} and c["chosen"] == "P2"
    with pytest.raises(ValueError):
        bench.choose_prompt(r, ["P9"])
