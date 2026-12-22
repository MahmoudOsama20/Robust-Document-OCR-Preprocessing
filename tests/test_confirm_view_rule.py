"""scripts/confirm_view_rule.py: the pre-declared verdict and the run-once guards."""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import confirm_view_rule as c


def _row(cond, err, aspect, view):
    return {"located": 1, "condition": cond, "corner_error": err, "aspect_err": aspect, "view_err": view}


def test_verdict_applies_both_conditions():
    good = [_row("distorted", 0.01, 0.2, 0.01)] * 9 + [_row("distorted", 0.01, 0.2, 0.2)]
    bad = [_row("distorted", 0.5, 0.5, 0.5)] * 4
    rep = c.verdict([*good, *bad, {"located": 0, "condition": "low_light"}])
    assert rep["rules"]["old"]["well_located_doubted_distorted"] == [10, 10]
    assert rep["rules"]["new"]["well_located_doubted_distorted"] == [1, 10]
    assert rep["new_rule_replaces_old"] and rep["photos"] == 15 and rep["located"] == 14
    missed = [_row("distorted", 0.5, 0.5, 0.01)] * 4
    assert not c.verdict([*good, *missed])["new_rule_replaces_old"]
    assert not c.verdict(good)["new_rule_replaces_old"]              # nothing mislocated: not shown


def test_guards(tmp_path):
    with pytest.raises(SystemExit, match="confirm-once"):
        c.main(["--out-dir", str(tmp_path)])
    (tmp_path / "view_confirm_signals.jsonl").write_text("")
    with pytest.raises(SystemExit, match="run once"):
        c.main(["--confirm-once", "--out-dir", str(tmp_path)])
