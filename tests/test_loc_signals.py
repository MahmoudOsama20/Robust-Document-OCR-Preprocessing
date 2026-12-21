"""scripts/loc_signals.py: same choice as the frozen localization, and sane geometry signals."""
import json
import runpy
from pathlib import Path

import numpy as np
import pytest

from docprep.geometry import locate_document
from docprep.midv import list_frames, load_template

ROOT = Path(__file__).resolve().parents[1]
SAMPLE = ROOT / "data" / "raw" / "midv500_sample"
G = runpy.run_path(str(ROOT / "scripts" / "loc_signals.py"), run_name="loc_signals")


def test_geometry_signals_of_an_axis_aligned_card():
    q = np.array([[100, 100], [500, 100], [500, 352], [100, 352]], float)
    s = G["geometry_signals"](q, (1000, 1000, 3), 400 / 252)
    assert s["aspect_err"] < 1e-6 and abs(s["min_angle"] - 90) < 1e-6
    assert s["outside_frac"] == 0.0 and abs(s["area_frac"] - 400 * 252 / 1e6) < 1e-4
    q[0] = [-47.3, 100]                                       # a corner outside the photo
    assert G["geometry_signals"](q, (1000, 1000, 3), 400 / 252)["outside_frac"] > 0


TEMPLATE = SAMPLE / "43_tur_id" / "images" / "43_tur_id.tif"


@pytest.mark.skipif(not TEMPLATE.exists(), reason="the committed sample has no template image (CI)")
def test_signals_reproduce_the_frozen_localization(tmp_path):
    ref = list_frames(["43_tur_id"], SAMPLE)[0]
    loc = locate_document(ref.image(), load_template("43_tur_id", SAMPLE))
    r = G["signals"]((f"dev/43_tur_id/{ref.name}", "43_tur_id", ref.name, str(SAMPLE)))
    assert r["located"] == 1 and r["source"] == loc.source
    assert abs(r["score"] - loc.score) < 5e-3            # keypoint RANSAC is not seeded
    assert np.abs(np.asarray(r["quad"]) - loc.quad).max() < 1.0
    assert r["corner_error"] < 0.10                           # the sample frame is found well

    frames = tmp_path / "frames.jsonl"
    frames.write_text(json.dumps({"id": r["id"], "set": "dev", "doctype": "43_tur_id",
                                  "frame": ref.name, "located": 1,
                                  "quad": loc.quad.round(2).tolist()}) + "\n")
    out = tmp_path / "out.jsonl"
    assert G["main"](["--frames", str(frames), "--out", str(out), "--root", str(SAMPLE),
                      "--tpl-root", str(SAMPLE), "--workers", "1"]) == 0
    (row,) = [json.loads(line) for line in out.read_text().splitlines()]
    assert row["matches_pack"] is True
    assert abs(row["pack_score"] - loc.score) < 1e-3              # same quad, deterministic score
    assert row["pack_corner_error"] < 0.10 and row["pack_aspect_err"] == row["pack_aspect_err"]


def test_test_sets_need_the_frozen_rule_flag(tmp_path):
    frames = tmp_path / "frames.jsonl"
    frames.write_text(json.dumps({"id": "test/x/CA00_01", "set": "test", "doctype": "x",
                                  "frame": "CA00_01", "located": 0, "quad": None}) + "\n")
    with pytest.raises(SystemExit, match="frozen-rule-confirmed"):
        G["main"](["--frames", str(frames), "--set", "test", "--out", str(tmp_path / "o.jsonl")])
    (tmp_path / "o.jsonl").write_text("")
    with pytest.raises(SystemExit, match="computed once"):
        G["main"](["--frames", str(frames), "--set", "test", "--frozen-rule-confirmed",
                   "--out", str(tmp_path / "o.jsonl")])
