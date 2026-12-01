# AGENTS.md

## Repository Overview
Robust Document OCR Preprocessing pipeline: deskew, adaptive binarization, noise removal, and empirical verification against Tesseract on the MIDV-500 dataset.

## Hard Rules
1. Python 3.12 only (`uv python pin 3.12`), type hints everywhere, `pathlib` exclusively (no `os.path` strings for file traversal), relative paths from repo root.
2. Package manager is `uv` only. Run commands with `uv run ...` or `uv --cache-dir .uv_cache run ...`.
3. Never invent numbers. Every figure or metric in docs/README must come directly from output files under `results/`. Unmeasured items must be marked as **UNVERIFIED**.
4. Leakage-safe evaluation: splits are made strictly by document type (`configs/splits.json`). Parameter tuning is performed solely on the `dev` partition. The `test` partition is run once at the final stage.
5. Every stage ends with:
   - Tests passing (`uv run pytest -q`)
   - Progress entry appended to `docs/PROGRESS.md`
   - Git commit: `stage-N: <title>`
6. All files under `data/` are read-only.
