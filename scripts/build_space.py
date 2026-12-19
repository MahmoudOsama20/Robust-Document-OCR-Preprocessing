"""Assemble the deployable demo bundle (Docker image for Render's free tier).

    uv run python scripts/build_space.py                     # -> dist/space/

The bundle holds the demo app, a Dockerfile and render.yaml, a copy of src/docprep, the 50 blank
MIDV-500 templates with their field boxes, and six example photos from document types held out
from tuning (converted to JPEG). It needs the dataset downloaded by Stage 2 (data/raw/midv500,
data/raw/midv2019). dist/space/ can be its own git repository (the demo repo Render deploys);
rebuilding keeps its .git folder.
"""
from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

import cv2

REPO = Path(__file__).resolve().parents[1]
RAW = REPO / "data" / "raw"
OUT = REPO / "dist" / "space"

# example file name -> source frame (all from the 14 test-split types; see configs/splits.json)
EXAMPLES = {
    "deu_id_hand.jpg": "midv500/15_deu_id_old/images/HA/HA15_15.tif",
    "fin_id_keyboard.jpg": "midv500/24_fin_id/images/KA/KA24_15.tif",
    "esp_id_distorted.jpg": "midv2019/images/DG/DG21_15.tif",
    "chl_id_clutter.jpg": "midv500/07_chl_id/images/CS/CS07_15.tif",
    "deu_passport_table.jpg": "midv500/16_deu_passport_new/images/TA/TA16_15.tif",
    "fin_id_lowlight.jpg": "midv2019/images/LX/LX24_15.tif",
}


def build(out: Path = OUT) -> Path:
    if (out / "pyproject.toml").exists() or out.resolve() in (REPO, REPO.parent):
        sys.exit(f"refusing to clear {out}: it looks like a project folder, pick an empty one")
    out.mkdir(parents=True, exist_ok=True)
    for old in out.iterdir():                      # clear the previous build, keep .git
        if old.name != ".git":
            shutil.rmtree(old) if old.is_dir() else old.unlink()
    space = REPO / "space"
    for name in ("app.py", "demo_core.py", "requirements.txt", "Dockerfile", "render.yaml",
                 ".dockerignore"):
        shutil.copy2(space / name, out / name)
    shutil.copy2(space / "DEMO_README.md", out / "README.md")
    shutil.copy2(REPO / "LICENSE", out / "LICENSE")
    shutil.copytree(REPO / "src" / "docprep", out / "docprep",
                    ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))

    src_root = RAW / "midv500"
    doctypes = sorted(p.parent.parent.name for p in src_root.glob("*/ground_truth/*.json")
                      if p.stem == p.parent.parent.name)
    if len(doctypes) != 50:
        sys.exit(f"expected 50 templates in {src_root}, found {len(doctypes)}; run Stage 2 first")
    for dt in doctypes:
        for sub, ext in (("images", ".tif"), ("ground_truth", ".json")):
            dst = out / "templates" / dt / sub / f"{dt}{ext}"
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src_root / dt / sub / f"{dt}{ext}", dst)

    (out / "examples").mkdir()
    for name, rel in EXAMPLES.items():
        img = cv2.imread(str(RAW / rel), cv2.IMREAD_COLOR)
        if img is None:
            sys.exit(f"missing example frame {RAW / rel}")
        cv2.imwrite(str(out / "examples" / name), img, [cv2.IMWRITE_JPEG_QUALITY, 92])

    size = sum(p.stat().st_size for p in out.rglob("*")
               if p.is_file() and ".git" not in p.relative_to(out).parts) / 1e6
    print(f"bundle: {out}  ({len(doctypes)} templates, {len(EXAMPLES)} examples, {size:.0f} MB)")
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", type=Path, default=OUT)
    args = ap.parse_args()
    build(args.out)


if __name__ == "__main__":
    main()
