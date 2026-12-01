"""Repository-relative paths. Everything is resolved from the repo root with pathlib."""
from __future__ import annotations

from pathlib import Path

REPO_ROOT: Path = Path(__file__).resolve().parents[2]
DATA_DIR: Path = REPO_ROOT / "data"
RAW_DIR: Path = DATA_DIR / "raw"
SAMPLE_DIR: Path = RAW_DIR / "midv500_sample"
CONFIGS_DIR: Path = REPO_ROOT / "configs"
RESULTS_DIR: Path = REPO_ROOT / "results"
FIGURES_DIR: Path = RESULTS_DIR / "figures"
