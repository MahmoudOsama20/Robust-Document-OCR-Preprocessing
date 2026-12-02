from __future__ import annotations

import numpy as np

from docprep.localize import corner_errors_any_start
from docprep.metrics import field_cer
from docprep.midv import Field, Template, is_latin
from docprep.rectify import crop_field, field_in_frame, field_on_canvas, rectify
from docprep.stats import cluster_bootstrap_ci


def _tpl(w: int = 856, h: int = 540) -> Template:
    box = np.array([[100, 100], [300, 100], [300, 130], [100, 130]], np.float32)
    return Template("99_xx_id", w, h, (Field("f1", box, "ABC"),))


def test_is_latin() -> None:
    assert is_latin("Müller-Lüdenscheidt 12.05.1980")
    assert not is_latin("ΕΛΛ/GRC")
    assert not is_latin("ТКАЧЕНКО/TKACHENKO")
    assert is_latin("01-01-1980")


def test_template_format_and_300dpi_canvas() -> None:
    assert _tpl().format == "ID1"
    assert _tpl().canvas_size() == (1011, 638)
    assert _tpl(1040, 732).format == "ID3"
    assert _tpl(1040, 732).canvas_size() == (1476, 1039)


def test_field_cer_normalises_case_and_diacritics() -> None:
    assert field_cer("müller", "MULLER") == 0.0
    assert field_cer("", "ABCD") == 1.0
    assert field_cer("ABXD", "ABCD") == 0.25
    assert field_cer("a very long hallucination", "AB") == 1.0     # capped


def test_rectify_maps_field_box_back_to_canvas() -> None:
    """Draw a black box where the field is, warp the card into a tilted frame, rectify back."""
    tpl = _tpl()
    w, h = tpl.canvas_size()
    card = np.full((h, w, 3), 230, np.uint8)
    fq = field_on_canvas(tpl.fields[0], tpl).astype(int)
    card[fq[0, 1]:fq[2, 1], fq[0, 0]:fq[1, 0]] = 0
    frame_quad = np.array([[220, 300], [880, 260], [910, 700], [190, 720]], np.float32)
    import cv2
    m = cv2.getPerspectiveTransform(np.array([[0, 0], [w, 0], [w, h], [0, h]], np.float32),
                                    frame_quad)
    frame = cv2.warpPerspective(card, m, (1080, 1000), borderValue=(90, 60, 40))
    back = rectify(frame, frame_quad, tpl)
    crop = crop_field(back, field_on_canvas(tpl.fields[0], tpl), pad=0.0)
    assert crop.mean() < 40                     # the crop is the black field box
    assert field_in_frame(tpl.fields[0], tpl, frame_quad, frame.shape)
    assert not field_in_frame(tpl.fields[0], tpl, frame_quad - [400, 0], frame.shape)


def test_corner_errors_ignore_start_corner() -> None:
    gt = np.array([[0, 0], [10, 0], [10, 6], [0, 6]], np.float32)
    rotated_start = np.roll(gt, 2, axis=0)      # same quad, starts at the opposite corner
    assert max(corner_errors_any_start(rotated_start, gt)) == 0.0


def test_cluster_bootstrap_ci_brackets_mean() -> None:
    vals = [0.0, 0.1, 0.0, 1.0, 0.9, 1.0]
    clusters = ["a", "a", "a", "b", "b", "b"]
    m, lo, hi = cluster_bootstrap_ci(vals, clusters, n_boot=500)
    assert lo <= m <= hi
    assert abs(m - 0.5) < 1e-9


def test_list_frames_reads_flat_midv2019_layout(tmp_path) -> None:  # type: ignore[no-untyped-def]
    from docprep.midv import list_frames
    for cd, n in (("LG", "02"), ("DX", "02"), ("LG", "05")):
        (tmp_path / "images" / cd).mkdir(parents=True, exist_ok=True)
        (tmp_path / "ground_truth" / cd).mkdir(parents=True, exist_ok=True)
        (tmp_path / "images" / cd / f"{cd}{n}_05.tif").write_bytes(b"x")
        (tmp_path / "ground_truth" / cd / f"{cd}{n}_05.json").write_text('{"quad": []}')
    refs = list_frames(["02_aut_drvlic_new"], tmp_path)
    assert sorted(r.name for r in refs) == ["DX02_05", "LG02_05"]
    assert {r.condition for r in refs} == {"low_light", "distorted"}
    assert {r.device for r in refs} == {"galaxy_s10", "iphone_xs_max"}


def test_scoreable_excludes_placeholders() -> None:
    import numpy as np
    from docprep.midv import Field
    q = np.zeros((4, 2), np.float32)
    assert Field("a", q, "Sojli").scoreable
    assert not Field("b", q, "*").scoreable
    assert not Field("c", q, "-").scoreable
    assert not Field("d", q, "ΕΛΛ").scoreable
