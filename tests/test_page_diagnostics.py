from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import pack_for_kaggle as pk
import page_diagnostics as pdg
from test_pack import _make_dataset

from docprep import bench
from docprep.midv import load_template


@pytest.fixture()
def run(tmp_path: Path, monkeypatch):  # type: ignore[no-untyped-def]
    ref = _make_dataset(tmp_path / "data")
    monkeypatch.setattr(pk, "load_template", lambda dt: load_template(dt, tmp_path / "data"))
    out = tmp_path / "pack"
    rec = pk.pack_frame(ref, "test", out, 92, 1920)
    (out / "frames.jsonl").write_text(json.dumps(rec) + "\n")
    frames = bench.load_frames(out, ["test"])
    texts: dict[tuple[str, str], str] = {}
    settings = [bench.PageSetting("e:raw", "raw", lambda i: "nothing here"),
                bench.PageSetting("e:card_prep", "card_prep", lambda i: "ABC 123")]
    rows = bench.run_page_settings(out, frames, settings, warmup=0, texts=texts)
    csv_path = tmp_path / "rows.csv"
    bench.write_rows(csv_path, rows)
    tx = tmp_path / "texts.jsonl"
    tx.write_text("\n".join(json.dumps({"setting": k[0], "id": k[1], "text": v})
                            for k, v in texts.items()) + "\n")
    return csv_path, tx, frames, rows


def test_frames_are_rebuilt_from_rows(run) -> None:  # type: ignore[no-untyped-def]
    _, _, frames, rows = run
    rebuilt = pdg.frames_from_rows(rows)
    assert [f["id"] for f in rebuilt] == [f["id"] for f in frames]
    assert len(rebuilt[0]["fields"]) == len(frames[0]["fields"])      # no duplicate per setting


def test_split_effect_and_cli_write_a_report(run, tmp_path: Path) -> None:  # type: ignore[no-untyped-def]
    csv_path, tx, _, rows = run
    eff = pdg.split_effect(rows, "e:card_prep", "e:raw", "doctype")
    assert next(iter(eff.values()))["effect"] < 0                          # the card read is better
    out = tmp_path / "report.json"
    assert pdg.main(["--rows", str(csv_path), "--texts", str(tx), "--out", str(out)]) == 0
    rep = json.loads(out.read_text())
    assert rep["found"] == 1 and "e:raw" in rep["settings"]


def test_corner_error_is_a_fraction_of_the_diagonal() -> None:
    g = [[0, 0], [100, 0], [100, 60], [0, 60]]
    assert pdg.corner_error({"located": 1, "quad": g, "gt_quad": g}) == 0.0
    off = [[0, 0], [100, 0], [100, 60], [0, 60 + 11.66]]           # one corner 11.66 px off
    assert abs(pdg.corner_error({"located": 1, "quad": off, "gt_quad": g}) - 0.1) < 1e-3
    assert pdg.corner_error({"located": 0, "quad": None, "gt_quad": g}) is None


def test_cli_localization_split(run, tmp_path: Path) -> None:  # type: ignore[no-untyped-def]
    csv_path, tx, frames, _ = run
    fj = tmp_path / "frames.jsonl"
    fj.write_text("".join(json.dumps(f) + "\n" for f in frames))
    out = tmp_path / "report.json"
    assert pdg.main(["--rows", str(csv_path), "--texts", str(tx), "--frames", str(fj),
                     "--out", str(out)]) == 0
    loc = json.loads(out.read_text())["localization"]
    assert loc["frames_well_located"] + loc["frames_mislocated"] == 1
