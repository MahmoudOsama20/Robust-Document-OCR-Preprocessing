"""Logic of docprep.vlm that needs neither torch nor a model: the fixed prompts, the
out-of-memory splitting and the self-test's pass/fail decision."""
from types import SimpleNamespace

import pytest

from docprep import vlm


class _OOM(Exception):
    pass


def _fake_torch():
    return SimpleNamespace(cuda=SimpleNamespace(OutOfMemoryError=_OOM, empty_cache=lambda: None))


def _reader(limit):
    """A Reader whose batches over `limit` images 'run out of memory'."""
    r = vlm.Reader.__new__(vlm.Reader)
    r.calls = []

    def read_batch(images, prompt, max_new_tokens):
        r.calls.append(len(images))
        if len(images) > limit:
            raise _OOM
        return [vlm.Reading(f"t{i}", 5, False, 100) for i in images]

    r._read_batch = read_batch
    return r


def test_prompts_are_the_three_pre_declared_ones():
    assert list(vlm.PROMPTS) == ["P1", "P2", "P3"]
    assert all(len(p) > 20 for p in vlm.PROMPTS.values())
    assert vlm.MAX_PIXELS == 1280 * 28 * 28 and vlm.MAX_NEW_TOKENS == 384


def test_oom_batch_is_split_and_order_is_kept():
    r = _reader(limit=2)
    out = r._read_safe(list(range(8)), "p", 10, _fake_torch())
    assert [x.text for x in out] == [f"t{i}" for i in range(8)]
    assert max(c for c in r.calls if c <= 2) == 2 and r.calls[0] == 8


def test_single_image_that_does_not_fit_raises():
    r = _reader(limit=0)
    with pytest.raises(_OOM):
        r._read_safe([1], "p", 10, _fake_torch())


def _self_test_reader(text, n_visual=500):
    return SimpleNamespace(dtype="float16", read=lambda imgs, prompt, max_new_tokens=0:
                           [vlm.Reading(text, 10, False, n_visual)])


def test_self_test_passes_only_when_the_card_is_read():
    ok = vlm.self_test(_self_test_reader("Passport\nSmith Anna\nNo 4821 7365\nDate of birth 14.03.1987"))
    assert ok["ok"] and ok["dtype"] == "float16"
    with pytest.raises(RuntimeError, match="self-test failed"):
        vlm.self_test(_self_test_reader("!!!!!!!!"))
    with pytest.raises(RuntimeError, match="pixel cap"):
        vlm.self_test(_self_test_reader("PASSPORT SMITH 4821 1987", n_visual=5000))


def test_rendered_test_image_is_a_colour_card_shape():
    img = vlm.render_test_image()
    assert img.shape == (640, 1010, 3) and img.min() < 100 and img.max() > 200


def test_degenerate_means_cut_off_and_no_letter_or_digit():
    assert vlm.Reading("!" * 384, 384, True, 1000).degenerate
    assert vlm.Reading("", 384, True, 1000).degenerate
    assert not vlm.Reading("!!!", 3, False, 1000).degenerate          # the model stopped by itself
    assert not vlm.Reading("No 4821 !!!", 384, True, 1000).degenerate


def test_canary_counts_degenerate_outputs():
    reader = SimpleNamespace(dtype="float16", read=lambda imgs, prompt, max_new_tokens=0: [
        vlm.Reading("!" * 24 if i % 2 else "SMITH", 24, True, 1200) for i in range(len(imgs))])
    out = vlm.canary(reader, [object()] * 6)
    assert out == {"n": 6, "degenerate": 3, "dtype": "float16", "median_visual_tokens": 1200}
