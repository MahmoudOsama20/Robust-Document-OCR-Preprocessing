"""Phase B: run OCR engines on the packed benchmark data (scripts/pack_for_kaggle.py).

An engine is wrapped as a `Setting`: a name plus a function that reads one field of one frame.
`run_settings` scores every setting on the same fields, so differences between settings are
paired. Heavy libraries (EasyOCR, PaddleOCR, docTR, ...) are imported only by the adapters in
the notebook, never here, so this module and its tests need nothing beyond the project's own
dependencies. Rules for how results are judged: docs/PHASE_B.md.
"""
from __future__ import annotations

import csv
import json
import shutil
import statistics
import subprocess
import time
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from numpy.typing import NDArray

from .evaluation import agg, paired_diff
from .fieldocr import FINAL_OPTIONS, OcrOptions, read_field
from .metrics import best_substring_distance, field_cer, normalize
from .rectify import crop_field

Image = NDArray[np.uint8]
Cards = dict[str, Image]                     # "card_raw" / "card_prep" / "card_gray" -> BGR or gray
ReadFn = Callable[[Cards, NDArray[np.float32], str], tuple[str, float]]
BASE = OcrOptions(name="base")


@dataclass(frozen=True)
class Setting:
    name: str                                 # e.g. "easyocr:card_prep"
    read: ReadFn
    needs: tuple[str, ...] = ("card_raw", "card_prep")
    sync: Callable[[], None] | None = None    # e.g. torch.cuda.synchronize, called around timing


def load_frames(root: Path, sets: Iterable[str]) -> list[dict]:
    wanted = set(sets)
    out = [json.loads(line) for line in (root / "frames.jsonl").read_text(encoding="utf-8")
           .splitlines()]
    return [r for r in out if r["set"] in wanted]


def load_cards(root: Path, frame: dict, needs: Iterable[str]) -> Cards:
    cards: Cards = {}
    for key in needs:
        flag = cv2.IMREAD_GRAYSCALE if key == "card_gray" else cv2.IMREAD_COLOR
        img = cv2.imread(str(root / frame[key]), flag)
        if img is None:
            raise FileNotFoundError(root / frame[key])
        cards[key] = img
    return cards


def crop_reader(read_crop: Callable[[Image], tuple[str, float]], card: str) -> ReadFn:
    """Setting function for engines that read one field crop (BGR) at a time."""
    def read(cards: Cards, box: NDArray[np.float32], ftype: str) -> tuple[str, float]:
        return read_crop(crop_field(cards[card], box))
    return read


def tesseract_settings() -> list[Setting]:
    """Tesseract on the same cards: base reading on both, and the frozen final reading."""
    def base(card: str) -> ReadFn:
        return lambda c, b, t: read_field(c[card], c[card], b, t, BASE)[:2]
    final: ReadFn = lambda c, b, t: read_field(c["card_prep"], c["card_gray"], b, t,
                                               FINAL_OPTIONS)[:2]
    return [Setting("tesseract:card_raw", base("card_raw"), ("card_raw",)),
            Setting("tesseract:card_prep", base("card_prep"), ("card_prep",)),
            Setting("tesseract:final", final, ("card_prep", "card_gray"))]


def gpu_used_mb() -> float | None:
    """Memory in use on GPU 0 according to nvidia-smi (None without a GPU)."""
    exe = shutil.which("nvidia-smi")
    if not exe:
        return None
    try:
        out = subprocess.run([exe, "--query-gpu=memory.used", "--format=csv,noheader,nounits",
                              "-i", "0"], capture_output=True, text=True, check=True).stdout
        return float(out.strip().splitlines()[0])
    except (OSError, subprocess.CalledProcessError, ValueError):
        return None


def run_settings(root: Path, frames: list[dict], settings: list[Setting], warmup: int = 10,
                 progress_every: int = 50) -> list[dict]:
    """One row per (setting, frame, field). Frames where the document was not found score 1.0
    (empty reading) under every setting, as in Stage 8."""
    rows: list[dict] = []
    warmed: set[str] = set()
    t0 = time.perf_counter()
    for i, fr in enumerate(frames, 1):
        base = {"set": fr["set"], "doctype": fr["doctype"], "frame": fr["frame"],
                "clip": fr["clip"], "condition": fr["condition"], "device": fr["device"],
                "located": fr["located"]}
        cards_by_setting: dict[str, Cards] = {}
        for s in settings:
            if fr["located"]:
                cards_by_setting[s.name] = load_cards(root, fr, s.needs)
        for s in settings:
            for f in fr["fields"]:
                if not fr["located"]:
                    text, conf, dt = "", -1.0, None
                else:
                    box = np.asarray(f["box"], np.float32)
                    cards = cards_by_setting[s.name]
                    if s.name not in warmed:                    # absorb start-up cost, unscored
                        for _ in range(warmup):
                            s.read(cards, box, f["ftype"])
                        warmed.add(s.name)
                    if s.sync:
                        s.sync()
                    t1 = time.perf_counter()
                    text, conf = s.read(cards, box, f["ftype"])
                    if s.sync:
                        s.sync()
                    dt = time.perf_counter() - t1
                c = field_cer(text, f["gt"])
                rows.append({**base, "setting": s.name, "field": f["name"], "ftype": f["ftype"],
                             "gt": f["gt"], "pred": text, "cer": round(c, 4),
                             "exact": int(c == 0.0), "conf": round(float(conf), 3),
                             "t_read": None if dt is None else round(dt, 5)})
        if i % progress_every == 0 or i == len(frames):
            print(f"  {i}/{len(frames)} frames  {time.perf_counter() - t0:.0f} s", flush=True)
    return rows


def effect_label(ci: list[float]) -> str:
    """Decision rule 1 of docs/PHASE_B.md for CER(prepared) - CER(raw)."""
    lo, hi = ci
    if hi < 0:
        return "helps"
    if lo > 0:
        return "hurts"
    return "not distinguishable from zero"


def timing(rows: list[dict]) -> dict[str, dict]:
    out: dict[str, dict] = {}
    for name in sorted({r["setting"] for r in rows}):
        t = sorted(r["t_read"] for r in rows if r["setting"] == name and r["t_read"] is not None)
        if t:
            out[name] = {"n": len(t), "median_ms": round(statistics.median(t) * 1000, 2),
                         "p95_ms": round(t[min(len(t) - 1, int(0.95 * len(t)))] * 1000, 2)}
    return out


@dataclass(frozen=True)
class PageSetting:
    """A whole-image reader: detector and recogniser together, one call per image.

    `image` is the packed variant it reads: "raw" (the camera photo), "card_raw" (located and
    straightened) or "card_prep" (plus the project's cleaning). Used for the whole-photo
    comparison, scored as in Stage 8: a field counts by its best-matching piece of the page text.
    """
    name: str                                 # e.g. "doctr_parseq:raw"
    image: str
    read: Callable[[Image], str]
    sync: Callable[[], None] | None = None


def boxes_to_text(items: Iterable[tuple[float, float, float, float, str]]) -> str:
    """Reading order for detectors that return loose boxes (x0, y0, x1, y1, text): boxes whose
    vertical centre falls inside the previous box of the line join that line; lines top to
    bottom, words left to right. Lines are joined with a newline."""
    boxes = sorted(items, key=lambda b: (b[1] + b[3]) / 2)
    lines: list[list[tuple[float, float, float, float, str]]] = []
    for b in boxes:
        cy = (b[1] + b[3]) / 2
        if lines:
            ref = lines[-1][-1]
            if ref[1] <= cy <= ref[3]:
                lines[-1].append(b)
                continue
        lines.append([b])
    return "\n".join(" ".join(w[4] for w in sorted(line, key=lambda b: b[0])) for line in lines)


def page_cer(page_text: str, gt: str) -> float:
    """Stage 8 whole-page score: edit distance of the field to its best-matching substring of the
    page text, over the field length, capped at 1.0 (empty ground truth counts as 0)."""
    target = normalize(gt)
    if not target:
        return 0.0
    return min(1.0, best_substring_distance(target, normalize(page_text)) / len(target))


def _page_rows(fr: dict, setting: str, readable: bool, text: str, dt: float | None) -> list[dict]:
    """The field rows of one frame for one whole-image setting (shared by every page runner, so
    all of them score identically). `dt` goes on the first field only: a timing is per image."""
    base = {"set": fr["set"], "doctype": fr["doctype"], "frame": fr["frame"],
            "clip": fr["clip"], "condition": fr["condition"], "device": fr["device"],
            "located": fr["located"]}
    rows = []
    for k, f in enumerate(fr["fields"]):
        c = page_cer(text, f["gt"]) if readable else 1.0
        rows.append({**base, "setting": setting, "field": f["name"], "ftype": f["ftype"],
                     "gt": f["gt"], "pred": "", "cer": round(c, 4), "exact": int(c == 0.0),
                     "conf": -1.0, "t_read": None if (dt is None or k) else round(dt, 5)})
    return rows


def is_readable(image: str, fr: dict) -> bool:
    """A raw-photo setting reads every frame; a card setting needs the document to have been
    found (on an unlocated frame it scores 1.0 like every other setting, decision rule 6)."""
    return image == "raw" or bool(fr["located"])


def run_page_settings(root: Path, frames: list[dict], settings: list[PageSetting],
                      warmup: int = 2, progress_every: int = 25,
                      texts: dict[tuple[str, str], str] | None = None) -> list[dict]:
    """One row per (setting, frame, field), the same columns as `run_settings`.

    The fields are those of every frame, located or not (see `is_readable`). `t_read` is the time
    of the one call on the image, stored on the frame's first field only so that a timing is per
    image, not per field. If `texts` is given, the page text of every read is stored in it under
    (setting, frame id), so a control can be scored afterwards without reading the images again.
    """
    rows: list[dict] = []
    warmed: set[str] = set()
    t0 = time.perf_counter()
    for i, fr in enumerate(frames, 1):
        for s in settings:
            readable = is_readable(s.image, fr)
            text, dt = "", None
            if readable:
                img = load_cards(root, fr, [s.image])[s.image]
                if s.name not in warmed:
                    for _ in range(warmup):
                        s.read(img)
                    warmed.add(s.name)
                if s.sync:
                    s.sync()
                t1 = time.perf_counter()
                text = s.read(img)
                if s.sync:
                    s.sync()
                dt = time.perf_counter() - t1
            if texts is not None:
                texts[(s.name, fr["id"])] = text
            rows += _page_rows(fr, s.name, readable, text, dt)
        if i % progress_every == 0 or i == len(frames):
            print(f"  {i}/{len(frames)} frames  {time.perf_counter() - t0:.0f} s", flush=True)
    return rows


def page_rows_from_texts(frames: list[dict], inputs: dict[str, str],
                         texts: dict[tuple[str, str], str]) -> list[dict]:
    """Score page texts that were produced elsewhere (e.g. in batches by a vision-language model).

    `inputs` maps a setting name to the image it read ("raw", "card_raw", "card_prep"); `texts`
    holds (setting, frame id) -> text for every readable frame. Rows are exactly those
    `run_page_settings` would give for the same texts; `t_read` is None (batched reads have no
    per-image time). A readable frame with no text is an error, not a silent 1.0.
    """
    rows: list[dict] = []
    for fr in frames:
        for name, image in inputs.items():
            readable = is_readable(image, fr)
            if readable and (name, fr["id"]) not in texts:
                raise KeyError(f"no text for {name} on {fr['id']}")
            rows += _page_rows(fr, name, readable, texts.get((name, fr["id"]), ""), None)
    return rows


def choose_prompt(rows: list[dict], prompts: list[str]) -> dict:
    """Pre-declared prompt selection (docs/PHASE_B.md, rule 13).

    Rows are named `<prompt>:<input>`. A prompt's score is the mean over its inputs of the mean
    field CER; the lowest score wins and a tie goes to the prompt listed first.
    """
    scores: dict[str, float] = {}
    detail: dict[str, dict[str, float]] = {}
    for p in prompts:
        per_input: dict[str, list[float]] = {}
        for r in rows:
            name, _, image = r["setting"].partition(":")
            if name == p:
                per_input.setdefault(image, []).append(float(r["cer"]))
        if not per_input:
            raise ValueError(f"no rows for prompt {p}")
        detail[p] = {i: round(sum(v) / len(v), 4) for i, v in per_input.items()}
        scores[p] = round(sum(detail[p].values()) / len(detail[p]), 4)
    best = min(scores.values())
    return {"scores": scores, "per_input": detail,
            "chosen": next(p for p in prompts if scores[p] == best)}


def null_control_rows(frames: list[dict], texts: dict[tuple[str, str], str]) -> list[dict]:
    """Chance floor of the page score, on the frames where the pipeline found the card.

    Every such frame's fields are scored against the page text the same setting produced for
    another *found* frame of a *different document type* (the next one in list order), so any
    match is by chance. Frames where the card was not found are left out on both sides: their
    card text is empty, which would push the chance floor of the card inputs up and put the three
    inputs on different footing. Compare these rows with the settings' CER on found frames
    (`on_located_frames_only`). Rows are named `<setting>:null`. A reader that prints more text
    scores better here by luck alone; the gap between a setting and its null is what its reading
    is worth.
    """
    rows: list[dict] = []
    found = [fr for fr in frames if fr["located"]]
    for name in sorted({k[0] for k in texts}):
        usable = [fr for fr in found if (name, fr["id"]) in texts]
        for i, fr in enumerate(usable):
            other = next((usable[(i + d) % len(usable)] for d in range(1, len(usable))
                          if usable[(i + d) % len(usable)]["doctype"] != fr["doctype"]), None)
            if other is None:
                continue
            page = texts[(name, other["id"])]
            for f in fr["fields"]:
                c = page_cer(page, f["gt"])
                rows.append({"set": fr["set"], "doctype": fr["doctype"], "frame": fr["frame"],
                             "clip": fr["clip"], "condition": fr["condition"],
                             "device": fr["device"], "located": fr["located"],
                             "setting": f"{name}:null", "field": f["name"], "ftype": f["ftype"],
                             "gt": f["gt"], "pred": "", "cer": round(c, 4),
                             "exact": int(c == 0.0), "conf": -1.0, "t_read": None})
    return rows


def summarise(rows: list[dict], effects: list[tuple[str, str]]) -> dict:
    """Mean CER with clip-clustered CI per setting, and the paired preprocessing effect.

    `effects` lists (prepared_setting, raw_setting) pairs; the effect is CER(prepared) -
    CER(raw) on the same fields, labelled by `effect_label`.
    """
    names = sorted({r["setting"] for r in rows})
    out: dict = {"settings": {n: agg([r for r in rows if r["setting"] == n]) for n in names},
                 "timing": timing(rows), "effects": {}}
    for prep, raw in effects:
        if prep in names and raw in names:
            d = paired_diff(rows, prep, raw)
            out["effects"][f"{prep} - {raw}"] = {**d, "verdict": effect_label(d["ci95"])}
    return out


def compare_to_reference(rows: list[dict], reference_csv: Path,
                         mapping: dict[str, str]) -> dict:
    """Decision rule 4: our Tesseract run on the packed cards against the Stage 8 numbers.

    `mapping` is {our setting: Stage 8 setting}. The Stage 8 mean is taken over the same kind of
    fields (ground truth with a letter or digit) of the 'midv500' frames of the packed document
    types; `inside_ci` says whether it lies in our 95% interval.
    """
    ours_types = {r["doctype"] for r in rows}
    ref = [r for r in csv.DictReader(reference_csv.open(encoding="utf-8"))
           if r["doctype"] in ours_types and any(c.isalnum() for c in r["gt"])]
    out: dict = {}
    for mine, theirs in mapping.items():
        a = agg([r for r in rows if r["setting"] == mine])
        theirs_rows = [float(r["cer"]) for r in ref if r["setting"] == theirs]
        m = sum(theirs_rows) / max(len(theirs_rows), 1)
        out[mine] = {"ours": a["mean_cer"], "ours_ci95": a["cer_ci95"], "stage8": round(m, 4),
                     "stage8_setting": theirs, "n_ours": a["n_fields"],
                     "n_stage8": len(theirs_rows),
                     "inside_ci": a["cer_ci95"][0] <= m <= a["cer_ci95"][1]}
    return out


def write_rows(path: Path, rows: list[dict]) -> None:
    cols = ["set", "setting", "doctype", "frame", "clip", "condition", "device", "located",
            "field", "ftype", "gt", "pred", "cer", "exact", "conf", "t_read"]
    with path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)


def read_rows(path: Path) -> list[dict]:
    """Inverse of `write_rows` (types restored), e.g. for rows produced in another process."""
    out: list[dict] = []
    for r in csv.DictReader(path.open(encoding="utf-8")):
        r["cer"], r["conf"] = float(r["cer"]), float(r["conf"])
        r["exact"], r["located"] = int(r["exact"]), int(r["located"])
        r["t_read"] = float(r["t_read"]) if r["t_read"] != "" else None
        out.append(r)
    return out
