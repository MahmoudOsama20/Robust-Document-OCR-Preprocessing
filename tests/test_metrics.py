from __future__ import annotations

from docprep.metrics import best_substring_distance, levenshtein, normalize, score_fields


def test_levenshtein_basic() -> None:
    assert levenshtein("kitten", "sitting") == 3
    assert levenshtein("", "abc") == 3


def test_substring_distance_finds_field_anywhere() -> None:
    assert best_substring_distance("ACAR", "XX ACAR YY") == 0
    assert best_substring_distance("ACAR", "XX AGAR YY") == 1


def test_normalize_strips_turkish_diacritics() -> None:
    assert normalize("TÜRKİYE  kimlik") == "TURKIYE KIMLIK"


def test_score_fields_exact_and_capped() -> None:
    s = score_fields("HAKAN 22.05.1975", {"name": "HAKAN", "id": "12345678902"})
    assert s.per_field["name"] == 0.0
    assert s.per_field["id"] <= 1.0
    assert s.exact_rate == 0.5
