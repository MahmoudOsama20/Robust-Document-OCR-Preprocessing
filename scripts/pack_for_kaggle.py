"""Phase B: pack the evaluation frames into a compact dataset for the Kaggle benchmark.

The benchmark (PaddleOCR, docTR, EasyOCR, a vision-language model, Tesseract) runs on a Kaggle
GPU, which cannot see the 4.5 GB MIDV download. For every evaluation frame this script writes

    raw/<set>/<doctype>/<frame>.jpg          the camera photo (what an engine sees without us)
    card_raw/<set>/<doctype>/<frame>.jpg     document found + straightened to 300 DPI, nothing else
    card_prep/<set>/<doctype>/<frame>.jpg    + noise-gated denoise + background division (colour)
    card_gray/<set>/<doctype>/<frame>.jpg    luminance variant (Tesseract's confidence ensemble)
    frames.jsonl                             one line per frame: metadata, located quad, timing and
                                             the scoreable fields (name, type, true value, box on
                                             the 300 DPI card)
    MANIFEST.json                            what was packed, how, with which software versions
    splits.json                              copy of configs/splits.json
    reference/                               copies of the Stage 8 result CSVs (to check the Kaggle
                                             Tesseract numbers against the local ones)

so that every engine reads exactly the same pixels, with and without our preprocessing.
All cards are the output of the frozen pipeline (docprep.pipeline); nothing is tuned here.

Sets
  dev       dev document types, one frame per clip (default frame 15: 35 types x 10 clips)
  test      test document types, all frames (14 types x 30). Packing is only copying: the test
            *benchmark* is still run once, under rules fixed beforehand (docs/PLAN.md)
  midv2019  test document types in MIDV-2019, if data/raw/midv2019 exists

Run (on the lab PC, in the project folder):
    uv run python scripts/pack_for_kaggle.py
    uv run python scripts/pack_for_kaggle.py --verify-only
Output: dist/kaggle/ and dist/docprep-bench.zip  (upload one of them as a private Kaggle dataset)
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import shutil
import subprocess
import sys
import time
import zipfile
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

os.environ.setdefault("OMP_THREAD_LIMIT", "1")

import cv2
import numpy as np

from docprep import __version__
from docprep.fieldocr import field_type
from docprep.geometry import locate_document, sharpness
from docprep.midv import (
    MIDV500_DIR,
    MIDV2019_DIR,
    SPLITS_PATH,
    FrameRef,
    list_frames,
    load_splits,
    load_template,
)
from docprep.paths import REPO_ROOT, RESULTS_DIR
from docprep.pipeline import NOISE_THRESHOLD, preprocess_canvas
from docprep.rectify import field_in_frame, field_on_canvas, rectify

SETS = ("dev", "test", "midv2019")
IMAGE_DIRS = ("raw", "card_raw", "card_prep", "card_gray")


def save_jpeg(path: Path, img: np.ndarray, quality: int) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, quality])
    if not ok:
        raise RuntimeError(f"could not encode {path}")
    path.write_bytes(buf.tobytes())
    return len(buf)


def shrink(img: np.ndarray, max_side: int) -> np.ndarray:
    s = max_side / max(img.shape[:2])
    if s >= 1.0:
        return img
    return cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)


def pack_frame(ref: FrameRef, set_name: str, out: Path, quality: int, raw_max_side: int) -> dict:
    tpl = load_template(ref.doctype)
    img = ref.image()
    gt_quad = ref.quad()
    fields = [f for f in tpl.fields if f.scoreable and field_in_frame(f, tpl, gt_quad, img.shape)]
    rel = f"{set_name}/{ref.doctype}/{ref.name}.jpg"
    raw = shrink(img, raw_max_side)
    rec: dict = {
        "id": f"{set_name}/{ref.doctype}/{ref.name}", "set": set_name, "doctype": ref.doctype,
        "frame": ref.name, "clip": ref.clip, "condition": ref.condition, "device": ref.device,
        "format": tpl.format, "raw_size": [int(raw.shape[1]), int(raw.shape[0])],
        "raw_scale": round(raw.shape[1] / img.shape[1], 6),
        "gt_quad": gt_quad.round(2).tolist(), "raw": f"raw/{rel}", "located": 0,
    }
    save_jpeg(out / "raw" / rel, raw, quality)

    t0 = time.perf_counter()
    loc = locate_document(img, tpl)
    rec["t_locate"] = round(time.perf_counter() - t0, 3)
    if loc is None:
        rec.update(loc_source="none", quad=None, fields=[
            {"name": f.name, "ftype": None, "gt": f.value, "box": None} for f in fields])
        return rec
    t1 = time.perf_counter()
    canvas = rectify(img, loc.quad, tpl)
    prep = preprocess_canvas(canvas)
    rec["t_preprocess"] = round(time.perf_counter() - t1, 3)
    rec.update(
        located=1, loc_source=loc.source, quad=loc.quad.round(2).tolist(),
        card_raw=f"card_raw/{rel}", card_prep=f"card_prep/{rel}", card_gray=f"card_gray/{rel}",
        card_size=[int(canvas.shape[1]), int(canvas.shape[0])],
        noise_sigma=round(float(prep.noise_sigma), 3), denoised=int(prep.denoised),
        sharpness=round(float(sharpness(cv2.cvtColor(canvas, cv2.COLOR_BGR2GRAY))), 2),
        fields=[{"name": f.name, "ftype": field_type(f.value), "gt": f.value,
                 "box": field_on_canvas(f, tpl).round(2).tolist()} for f in fields])
    save_jpeg(out / "card_raw" / rel, canvas, quality)
    save_jpeg(out / "card_prep" / rel, prep.color, quality)
    save_jpeg(out / "card_gray" / rel, prep.gray, quality)
    return rec


def select_frames(set_name: str, dev_frames: list[str], types: list[str] | None
                  ) -> list[FrameRef]:
    splits = load_splits()
    if set_name == "dev":
        frames = list_frames(types or splits["dev"], MIDV500_DIR)
        return [f for f in frames if f.name.split("_")[-1] in dev_frames]
    if set_name == "test":
        return list_frames(types or splits["test"], MIDV500_DIR)
    return list_frames(types or splits["test"], MIDV2019_DIR) if MIDV2019_DIR.exists() else []


def git_commit() -> str:
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, capture_output=True,
                              text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def folder_stats(out: Path) -> dict:
    stats = {}
    for d in IMAGE_DIRS:
        files = list((out / d).rglob("*.jpg"))
        stats[d] = {"files": len(files), "mb": round(sum(p.stat().st_size for p in files) / 1e6, 1)}
    return stats


def verify(out: Path) -> int:
    """Check that every file in frames.jsonl exists and every box lies inside its card."""
    problems: list[str] = []
    n = nf = 0
    per_set: dict[str, int] = {}
    for line in (out / "frames.jsonl").read_text(encoding="utf-8").splitlines():
        r = json.loads(line)
        n += 1
        per_set[r["set"]] = per_set.get(r["set"], 0) + 1
        if not (out / r["raw"]).exists():
            problems.append(f"{r['id']}: missing raw")
        if not r["located"]:
            continue
        for key in ("card_raw", "card_prep", "card_gray"):
            if not (out / r[key]).exists():
                problems.append(f"{r['id']}: missing {key}")
        w, h = r["card_size"]
        img = cv2.imread(str(out / r["card_prep"]), cv2.IMREAD_COLOR)
        if img is None or img.shape[1] != w or img.shape[0] != h:
            problems.append(f"{r['id']}: card_prep size differs from card_size")
        for f in r["fields"]:
            nf += 1
            b = np.asarray(f["box"])
            if b.min() < -1 or b[:, 0].max() > w + 1 or b[:, 1].max() > h + 1:
                problems.append(f"{r['id']}/{f['name']}: box outside card")
    print(f"verify: {n} frames {per_set}, {nf} fields on located frames, "
          f"{len(problems)} problem(s)")
    for p in problems[:20]:
        print("  ", p)
    return 1 if problems else 0


def make_zip(out: Path, zip_path: Path) -> None:
    if zip_path.exists():
        zip_path.unlink()
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_STORED) as z:     # JPEGs do not compress
        for p in sorted(out.rglob("*")):
            if p.is_file():
                z.write(p, p.relative_to(out).as_posix())
    print(f"zip: {zip_path}  {zip_path.stat().st_size / 1e6:.0f} MB")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out", type=Path, default=REPO_ROOT / "dist" / "kaggle")
    ap.add_argument("--sets", nargs="*", default=list(SETS), choices=SETS)
    ap.add_argument("--dev-frames", nargs="*", default=["15"],
                    help="frame numbers kept per dev clip (default: 15)")
    ap.add_argument("--types", nargs="*", help="(debug) restrict to these document types")
    ap.add_argument("--quality", type=int, default=92, help="JPEG quality")
    ap.add_argument("--raw-max-side", type=int, default=1920,
                    help="longer side of the raw photo in pixels (MIDV-2019 is 3840)")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    ap.add_argument("--no-zip", action="store_true")
    ap.add_argument("--verify-only", action="store_true")
    args = ap.parse_args(argv)

    out: Path = args.out
    if args.verify_only:
        return verify(out)
    if out.exists() and any(out.iterdir()):
        if not (out / "MANIFEST.json").exists():
            raise SystemExit(f"{out} exists and is not a previous pack: refusing to clear it")
        shutil.rmtree(out)
    out.mkdir(parents=True)

    t0 = time.perf_counter()
    records: list[dict] = []
    counts: dict[str, int] = {}
    for set_name in args.sets:
        frames = select_frames(set_name, args.dev_frames, args.types)
        counts[set_name] = len(frames)
        print(f"\n== {set_name}: {len(frames)} frames", flush=True)
        t1 = time.perf_counter()
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            futs = [pool.submit(pack_frame, f, set_name, out, args.quality, args.raw_max_side)
                    for f in frames]
            for i, fut in enumerate(as_completed(futs), 1):
                records.append(fut.result())
                if i % 25 == 0 or i == len(frames):
                    el = time.perf_counter() - t1
                    print(f"  {i}/{len(frames)}  {el:.0f} s  "
                          f"(~{el / i * (len(frames) - i):.0f} s left)", flush=True)
    records.sort(key=lambda r: r["id"])
    with (out / "frames.jsonl").open("w", encoding="utf-8") as fh:
        for r in records:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    shutil.copy(SPLITS_PATH, out / "splits.json")
    ref_dir = out / "reference"
    ref_dir.mkdir()
    for p in sorted(RESULTS_DIR.glob("stage8_fields_*_test.csv")):
        shutil.copy(p, ref_dir / p.name)

    located = [r for r in records if r["located"]]
    manifest = {
        "docprep_version": __version__, "git_commit": git_commit(),
        "python": platform.python_version(), "opencv": cv2.__version__,
        "created": time.strftime("%Y-%m-%d %H:%M:%S"),
        "pipeline": {"noise_threshold": NOISE_THRESHOLD, "card_dpi": 300,
                     "variants": {"raw": "camera photo", "card_raw": "located + rectified",
                                  "card_prep": "card_raw + gated bilateral + colour division 31",
                                  "card_gray": "luminance variant of card_prep"}},
        "jpeg_quality": args.quality, "raw_max_side": args.raw_max_side,
        "dev_frames": args.dev_frames,
        "frames": counts, "located": {s: sum(1 for r in located if r["set"] == s) for s in counts},
        "fields_on_located_frames": sum(len(r["fields"]) for r in located),
        "fields_on_all_frames": sum(len(r["fields"]) for r in records),
        "files": folder_stats(out), "seconds": round(time.perf_counter() - t0, 1),
        "note": "fields are the scoreable Latin-script fields fully inside the camera frame "
                "(docprep.midv.Field.scoreable, docprep.rectify.field_in_frame)",
    }
    (out / "MANIFEST.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    total = sum(p.stat().st_size for p in out.rglob("*") if p.is_file()) / 1e6
    print(f"\npacked {len(records)} frames ({len(located)} located), "
          f"{manifest['fields_on_located_frames']} fields, {total:.0f} MB in "
          f"{time.perf_counter() - t0:.0f} s -> {out}")
    rc = verify(out)
    if not args.no_zip and rc == 0:
        make_zip(out, out.parent / "docprep-bench.zip")
    return rc


if __name__ == "__main__":
    sys.exit(main())
