# Progress

Every number below is copied from a file under `results/`. Runs so far were made in
Claude's cloud workspace (Linux, Python 3.13.18, Tesseract 5.3.4, recorded in
`results/stage0_baseline.json`), not on the Windows lab machine. Re-run the scripts locally
to confirm them there; until then, Windows figures are **UNVERIFIED**.

Data: one MIDV-500 frame, `CA43_01` of `43_tur_id` (Turkish ID, clutter background),
taken from the MIT-licensed `fcakyon/midv500` test data and stored read-only under
`data/raw/midv500_sample/`. Field ground truth: `configs/sample_fields.json`.

---

## Stage 0: raw-photo baseline (2026-11-30)

Script: `scripts/stage0_baseline.py` -> `results/stage0_baseline.json`

- The card covers 20% of the 1080 x 1920 frame and is about 801 px wide (~238 DPI).
- Tesseract on the raw frame, `--psm 3`: mean field CER 0.678, exact fields 10%.
- `--psm 11` (sparse text): mean field CER 0.658, exact fields 10%; it reads cables and
  desk texture as text.
- Only the large title line is read exactly; ID number, birth date and expiry date all
  score CER 1.0.

Tests: `uv run pytest -q` -> 7 passed.

## Stage 1: card localization (2026-11-30)

Module: `src/docprep/localize.py`. Script: `scripts/stage1_localize.py` ->
`results/stage1_localization.json`, `results/figures/stage1_localized.jpg`.

- Winning cue: `bright_p80` (bright, low-saturation region).
- IoU with the annotated quad: 0.958.
- Corner error: TL 37.6 px, TR 26.1 px, BR 7.0 px, BL 7.2 px. The large top errors come
  from the card's rounded corners; Stage 2 refits straight edges to fix them.
- Runtime: 0.11 s on the cloud workspace CPU.

Tests: `uv run pytest -q` -> 7 passed (3 localization tests on a synthetic scene,
4 metric tests).

## Stage 2: data, split and field-level baselines (2026-12-01)

Run on the **Windows lab machine** (Windows 11, Tesseract 5.4.0.20240606, Python 3.12.7,
15 workers, 745 s). Source: `results/stage2_summary_dev.json`, `results/stage2_fields_dev.csv`,
`results/stage2_frames_dev.csv`.

Data (`scripts/stage2_download.py` -> `results/stage2_download_midv500.json`,
`data/raw/midv500/manifest.csv`): all 50 MIDV-500 types; frames 05, 15, 25 of every clip
(1,550 frames) plus per-frame corners and per-type field annotations; 4.27 GB on disk.

Split (`scripts/stage2_make_splits.py` -> `configs/splits.json`, seed 2026, by document type):
dev 35 types, test 14 types, `09_chn_id` excluded (no Latin-script field). Test not run.

Evaluation unit: one Latin-script field fully inside the frame, read on its own; field CER =
edit distance / length after upper-casing and stripping diacritics, capped at 1.0; 95% CIs by
cluster bootstrap over clips. Dev: 1,050 frames, 10,113 fields (627 cut-off and 1,020
non-Latin field instances excluded). Tesseract `eng`, `--oem 1`.

| Setting | Mean field CER [95% CI] | Exact match |
| :-- | :-- | :-- |
| `full_raw` (whole raw photo, `--psm 3`, field searched in page text) | 0.698 [0.664, 0.732] | 14.8% |
| `oracle_color` (annotated corners, 300 DPI, field crop, `--psm 7`) | 0.408 [0.383, 0.434] | 35.3% |
| `oracle_gray` | 0.412 [0.385, 0.438] | 35.1% |
| `detected_color` (Stage 1 corners, no orientation fix) | 0.753 [0.730, 0.775] | 9.1% |

Paired differences (cluster bootstrap):
- `oracle_color - full_raw`: -0.289 [-0.322, -0.257]. Geometry alone removes ~40% of the error.
- `oracle_gray - oracle_color`: +0.003 [-0.000, +0.007]. Gray conversion costs nothing.
- `detected_color - oracle_color`: +0.345 [+0.322, +0.369]. Automatic corners lose all of the gain.

By condition, `oracle_color` CER: table 0.291, keyboard 0.372, hand 0.384, clutter 0.393,
partial 0.679. By device: iPhone 5 0.377, Galaxy S3 0.440. By document type the range is
0.204 (`14_deu_id_new`) to 0.704 (`18_dza_passport`).

Localization on 1,050 dev frames: found 93.9%, median IoU 0.919, IoU >= 0.90 on 56%
(table 88%, partial 13%), median mean-corner error 26.2 px, 0.163 s per frame.

Diagnostics (computed from the CSVs above, not stored as separate files):
- On the 217 frames whose detected corners are within 15 px on average, `detected_color`
  CER is 0.447 vs 0.318 for `oracle_color` on the same frames. Template-based field crops
  need corner accuracy of a few pixels; only 8 of those frames fail completely, so
  orientation is a minor cause.
- `partial` frames are bimodal: 58 of 173 frames with fields score CER >= 0.95 even with
  annotated corners. Inspection of `PS01_15` shows heavy motion blur (card moving out of
  frame), which preprocessing cannot undo.

Implications for the plan:
- Stage 3 must refine corners to a few pixels (edge-line fitting) **and** make field
  extraction tolerant of small misregistration (larger crop window, then snap to the text
  line inside it).
- Add a blur quality gate (variance of Laplacian) that flags frames for re-capture instead
  of sending them to OCR.
- Photometric work (Stages 4-6) is measured against `oracle_gray`/`oracle_color`
  (0.41 CER), so its effect is not confounded with geometry errors.

Tests: `uv run pytest -q` -> 17 passed (Windows).

## Stage 3: geometry (2026-12-01)

Run on the **Windows lab machine** (Tesseract 5.4.0.20240606, OpenCV 5.0.0, 1,445 s).
Module `src/docprep/geometry.py`; script `scripts/stage3_geometry.py` ->
`results/stage3_summary_dev.json`, `results/stage3_fields_dev.csv`, `results/stage3_frames_dev.csv`.
Same 1,050 dev frames and 10,113 fields as Stage 2.

Methods:
- `s3_edge`: Stage 1 quad -> each side re-fitted as a straight line (gradient peaks on
  profiles across the middle 80% of the side, RANSAC + least squares) -> corners = line
  intersections -> orientation chosen by masked correlation with the template.
- `s3_kp`: SIFT keypoints of the template's static design (all annotated personal regions
  masked) matched to the frame, MAGSAC homography.
- `s3_best`: per frame, whichever of the two the masked template correlation prefers.
- `s3_best_ecc`: `s3_best` + ECC homography registration to the masked template.

| Setting | Mean field CER [95% CI] | Exact match |
| :-- | :-- | :-- |
| `oracle_color` (annotated corners) | 0.408 [0.383, 0.434] | 35.3% |
| `detected_color` (Stage 2 automatic) | 0.753 [0.730, 0.775] | 9.1% |
| `s3_edge` | 0.606 [0.572, 0.638] | 23.6% |
| `s3_kp` | 0.390 [0.363, 0.418] | 38.8% |
| **`s3_best`** | **0.383 [0.357, 0.410]** | **39.2%** |
| `s3_best_ecc` | 0.391 [0.365, 0.416] | 38.0% |

Paired differences (clip-clustered bootstrap; the first two computed from
`stage3_fields_dev.csv` with `docprep.evaluation.paired_diff`, the rest stored in the summary):
- `s3_best - detected_color`: -0.371 [-0.396, -0.346]
- `s3_best - oracle_color`: -0.026 [-0.035, -0.016]. Automatic geometry now matches, and
  slightly beats, the annotated corners. Per condition: table -0.018, keyboard -0.026,
  clutter -0.022, partial -0.061 (all CIs below 0), hand -0.010 [-0.037, +0.018].
  Interpretation: annotated corners are themselves imperfect, most clearly on partial
  frames where they lie outside the image.
- `s3_best - s3_kp`: -0.007 [-0.013, -0.001]; `s3_best - s3_edge`: -0.223 [-0.253, -0.195].
- `s3_best_ecc - s3_best`: +0.008 [+0.005, +0.011]. ECC makes results worse (accepted on
  40.9% of frames). **Dropped.**

Corner error against annotations (mean of 4 corners, document order):

| Method | Median | Within 5 px | Within 10 px | Failed |
| :-- | :-- | :-- | :-- | :-- |
| Stage 1 (`detected`) | 29.0 px | 1.1% | 9.5% | 6.1% |
| `edge` | 4.3 px | 51.6% | 53.9% | 6.1% |
| `kp` | 5.0 px | 49.8% | 73.7% | 15.7% |
| `best` | 4.3 px | 56.1% | 78.3% | 2.6% |

`best` within 10 px by condition: table 98.1%, clutter 91.4%, keyboard 91.0%, hand 81.0%,
partial 30.0%. Source of `best`: keypoints 711 frames, edges 312, none 27.

Orientation (986 frames with an edge quad): template correlation picks the right corner
order 77.9% of the time. Tesseract OSD on the rectified card is unsure on 81.2% and right
on 5.8%, so it is **not usable** on ID cards; the keypoint path needs no orientation step.

Blur gate (variance of Laplacian on the 300 DPI card; "unreadable" = frame CER >= 0.75 under
`s3_best_ecc`, 19.1% of 997 frames): AUC 0.808. Pre-declared rule (largest dev threshold
whose rejected frames are >= 75% unreadable) gives **threshold 70.5**: rejects 6.0% of frames,
75% of them unreadable (mean frame CER 0.851 vs 0.360 for kept frames), catching 23.7% of all
unreadable frames. Rejected frames by condition: partial 37, hand 15, keyboard 6,
clutter 5, table 5 (computed from `stage3_frames_dev.csv`). The gate is a re-capture prompt,
not a fix: most unreadable frames are not blurred and need the photometric stages.

Mean time per frame (Windows, 15 workers in parallel, so per-process times are inflated):
localize 0.167 s, refine + orientation 1.493 s (includes the Tesseract OSD experiment),
keypoints 0.642 s, ECC 1.921 s.

Decisions:
- Geometry frozen as **`s3_best`**: keypoints first choice, edge refinement + template
  orientation as fallback, chosen per frame by masked template correlation. No ECC.
- Blur gate threshold 70.5 (variance of Laplacian at 300 DPI), to be re-checked on test.
- Photometric stages (4-6) start from `s3_best` canvases; reference CER 0.383.

Assumption to report: keypoint localization requires the document type and a template
image. In MIDV-500 the template is the printed specimen itself; all annotated personal
regions are masked out, so matching uses only the static design, as a blank specimen would
in deployment. Document-type classification is out of scope.

`.gitignore` now tracks `data/raw/midv500_sample/` (one MIT-licensed frame, ~3 MB), so
Stages 0-1 are reproducible from a clone.

Tests: `uv run pytest -q` -> 21 passed.
