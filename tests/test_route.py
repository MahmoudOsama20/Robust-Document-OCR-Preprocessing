"""docprep.route: rule choice from localization alone, and the routed setting."""
import random

import numpy as np

from docprep import route


def _frames(n=60, seed=0):
    rnd = random.Random(seed)
    out = []
    for i in range(n):
        bad = i % 5 == 0
        out.append({"id": f"f{i}", "pack_corner_error": 0.3 if bad else 0.02,
                    "pack_score": rnd.uniform(0.0, 0.3) if bad else rnd.uniform(0.4, 0.9),
                    "pack_aspect_err": rnd.uniform(0.0, 0.05), "pack_min_angle": rnd.uniform(80, 90)})
    return out


def test_separable_signal_is_found_and_the_pair_is_not_preferred_without_gain():
    res = route.choose_rule(_frames())
    rule = res["chosen"]
    assert rule.j == 1.0 and rule.thresholds[0][0] == "pack_score" and len(rule.thresholds) == 1
    assert 0.3 <= rule.thresholds[0][1] <= 0.4
    assert res["n_mislocated"] == 12


def test_pair_wins_when_each_signal_catches_half():
    fr = _frames()
    for k, f in enumerate([f for f in fr if f["pack_corner_error"] > 0.1]):
        if k % 2:                     # half the bad ones look fine on score but have a bad aspect
            f["pack_score"], f["pack_aspect_err"] = 0.8, 0.5
    rule = route.choose_rule(fr)["chosen"]
    assert len(rule.thresholds) == 2 and rule.j == 1.0


def test_trusted_needs_a_found_card_and_routed_rows_pick_one_input_per_frame():
    rule = route.Rule((("pack_score", 0.35),))
    assert route.trusted(rule, True, {"pack_score": 0.5})
    assert not route.trusted(rule, True, {"pack_score": 0.2})
    assert not route.trusted(rule, False, None)
    rows = [{"setting": f"e:{s}", "doctype": "d", "clip": "d/CA", "frame": fr, "cer": c}
            for fr, (a, b) in (("F1", (0.5, 0.1)), ("F2", (0.2, 0.9))) for s, c in (("raw", a), ("card_prep", b))]
    out = route.routed_rows(rows, "e", {("d", "d/CA", "F1"): True, ("d", "d/CA", "F2"): False})
    assert [(r["frame"], r["cer"], r["setting"]) for r in out] == [("F1", 0.1, "e:routed"), ("F2", 0.2, "e:routed")]


def _view(aspect, tilt_deg, turn_deg, focal, size=(1080, 1920)):
    """Corners of a flat card of width `aspect`, height 1, seen by a pinhole camera."""
    t, p = np.radians([tilt_deg, turn_deg])
    rx = np.array([[1, 0, 0], [0, np.cos(t), -np.sin(t)], [0, np.sin(t), np.cos(t)]])
    ry = np.array([[np.cos(p), 0, np.sin(p)], [0, 1, 0], [-np.sin(p), 0, np.cos(p)]])
    c = np.array([[-aspect / 2, -.5, 0], [aspect / 2, -.5, 0], [aspect / 2, .5, 0], [-aspect / 2, .5, 0]])
    x = c @ (rx @ ry).T + [0.1, 0.2, 4.0]
    return x[:, :2] / x[:, 2:] * focal * max(size) + np.array(size) / 2


def test_view_error_accepts_steep_cards_and_rejects_wrong_shapes():
    for tilt, turn in ((0, 0), (50, 0), (0, 55), (40, 35)):
        for focal in (0.7, 1.0, 1.3):
            assert route.view_error(_view(1.586, tilt, turn, focal), (1080, 1920), 1.586) < 0.02
    flat = _view(1.586, 0, 0, 1.0)
    cut = flat.copy()
    cut[[1, 2], 0] -= 0.35 * (flat[1, 0] - flat[0, 0])            # a third of the card missed
    assert route.view_error(cut, (1080, 1920), 1.586) > 0.3
