"""Field-level OCR metrics.

field CER = min edit distance between the ground-truth field and ANY substring of the
OCR output, divided by the field length, capped at 1.0. Searching anywhere in the page
text slightly favours noisy outputs (more stray text to match by chance), so gains
measured with it are conservative.
"""
from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass


def normalize(text: str) -> str:
    """Upper-case, strip diacritics (Turkish dotted I etc.), collapse whitespace."""
    decomposed = unicodedata.normalize("NFKD", text)
    stripped = "".join(c for c in decomposed if not unicodedata.combining(c))
    return re.sub(r"\s+", " ", stripped.upper()).strip()


def levenshtein(a: str, b: str) -> int:
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def best_substring_distance(needle: str, hay: str) -> int:
    """Sellers (1980): edit distance of `needle` against its best-matching substring of `hay`."""
    if not needle:
        return 0
    prev = [0] * (len(hay) + 1)
    for i, cn in enumerate(needle, 1):
        cur = [i]
        for j, ch in enumerate(hay, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (cn != ch)))
        prev = cur
    return min(prev)


@dataclass(frozen=True)
class FieldScore:
    per_field: dict[str, float]

    @property
    def mean_cer(self) -> float:
        return sum(self.per_field.values()) / len(self.per_field)

    @property
    def exact_rate(self) -> float:
        return sum(v == 0.0 for v in self.per_field.values()) / len(self.per_field)

    def as_dict(self) -> dict[str, object]:
        return {"mean_cer": self.mean_cer, "exact_rate": self.exact_rate,
                "per_field": self.per_field}


def score_fields(ocr_text: str, fields: dict[str, str]) -> FieldScore:
    hay = normalize(ocr_text)
    per: dict[str, float] = {}
    for key, value in fields.items():
        target = normalize(value)
        per[key] = min(1.0, best_substring_distance(target, hay) / len(target))
    return FieldScore(per)


def field_cer(pred: str, gt: str) -> float:
    """CER of one field read on its own: edit distance / ground-truth length, capped at 1.0.

    Both sides go through `normalize` (upper-case, diacritics stripped, whitespace collapsed):
    the `eng` model cannot output most diacritics, so they are not counted as errors.
    """
    target = normalize(gt)
    if not target:
        return 0.0
    return min(1.0, levenshtein(normalize(pred), target) / len(target))
