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

## Stage 4: grayscale and illumination (2026-12-01)

Run on the **Windows lab machine** (Tesseract 5.4.0.20240606). Module
`src/docprep/photometric.py` (+ `src/docprep/stress.py`); script `scripts/stage4_photometric.py`
-> `results/stage4_summary_{real,stress}_dev.json`, `results/stage4_fields_{real,stress}_dev.csv`.
Geometry frozen at Stage 3 and cached in `results/geometry_dev.json` (kp 713, edge 310,
none 27 frames). Consistency check: the `color` setting reproduces Stage 3 `s3_best` exactly
(0.383 [0.357, 0.409]).

Reference and rule: a 3-type trial showed the colour crop beats BT.601 luminance, so the
reference became `color` (Stage 3 output) **before** the full dev run. A setting is adopted
only if its paired CER difference to `color` has a 95% CI entirely below 0; lowest mean wins.

Real set (1,050 dev frames, 10,113 fields, 2,444 s):

| Setting | Mean field CER [95% CI] | Exact | Diff vs `color` [95% CI] |
| :-- | :-- | :-- | :-- |
| `color` (reference) | 0.383 [0.357, 0.409] | 39.1% | n/a |
| **`color_div31`** (division per channel, 31 px) | **0.365 [0.340, 0.391]** | **40.2%** | **-0.018 [-0.022, -0.014]** |
| `color_div61` | 0.371 [0.347, 0.397] | 39.8% | -0.012 [-0.016, -0.007] |
| `lum_div31` | 0.369 [0.345, 0.395] | 39.9% | -0.014 [-0.018, -0.009] |
| `lum_div61` | 0.375 [0.350, 0.401] | 39.2% | -0.008 [-0.012, -0.004] |
| `maxch_div31` | 0.379 [0.354, 0.406] | 38.0% | -0.003 [-0.008, +0.002] |
| `lum` | 0.390 [0.364, 0.416] | 38.1% | +0.007 [+0.004, +0.011] |
| `lum_stretch` | 0.390 [0.364, 0.417] | 38.2% | +0.007 [+0.004, +0.011] |
| `maxch` | 0.394 [0.368, 0.421] | 37.1% | +0.011 [+0.007, +0.015] |
| `adapt` | 0.395 [0.370, 0.422] | 37.5% | +0.012 [+0.009, +0.016] |
| `lum_clahe` | 0.411 [0.385, 0.438] | 36.6% | +0.029 [+0.021, +0.036] |

`color_div31` vs `color` by condition (paired; computed from the fields CSV): hand -0.031
[-0.041, -0.022], keyboard -0.021 [-0.031, -0.011], partial -0.017 [-0.026, -0.009],
clutter -0.016 [-0.025, -0.008], table -0.005 [-0.014, +0.004]. Largest gains on
`18_dza_passport` and `28_hun_passport` (-0.050 each); slight losses on `22_est_id` (+0.014).

Stress set (frame 15 of each dev clip = 350 frames, 3,454 fields per condition; degradation
applied after rectification; 1,226 s). On the same frames without stress: `color` 0.394,
`color_div31` 0.378, `lum_div31` 0.384.

| Setting | dim | shadow | dim + shadow |
| :-- | :-- | :-- | :-- |
| `color` (reference) | 0.517 | 0.492 | 0.814 |
| `color_div31` | 0.491 (-0.026) | 0.379 (-0.114) | 0.765 (-0.049) |
| `lum` | 0.482 (-0.035) | 0.494 (+0.002) | 0.802 (-0.012) |
| **`lum_div31`** | **0.446 (-0.071)** | **0.377 (-0.115)** | **0.751 (-0.063)** |
| `lum_clahe` | 0.536 (+0.019) | 0.469 (-0.024) | 0.804 (-0.010) |
| `maxch_div31` | 0.472 (-0.045) | 0.390 (-0.102) | 0.771 (-0.043) |

(Mean field CER; in brackets the paired difference to `color`. All CIs are in the summary.)

`color_div31` vs `lum_div31` (paired, from the CSVs): real -0.0045 [-0.0075, -0.0013];
dim +0.045 [+0.034, +0.057]; shadow +0.001 [-0.004, +0.007]; dim + shadow +0.014
[+0.006, +0.021].

Findings:
- Background division is the one illumination step that helps everywhere. A cast shadow
  costs +0.098 CER (0.492 vs 0.394 on the same frames); division removes it (0.377-0.379).
- CLAHE hurts on real frames (+0.029) and under low light: it amplifies background texture
  and noise along with the text.
- Max-channel and per-field adaptive channels do not help: Tesseract already handles the
  coloured backgrounds better from the colour image.
- Colour vs luminance is a trade-off: colour is marginally better on real frames, but under
  low light, where sensor noise matters, luminance averages the three channels and reduces
  noise, so `lum_div31` wins clearly (0.446 vs 0.491).
- Preprocessing cost per frame (mean, canvas + crops): `lum_div31` 78 ms, `color_div31` 234 ms.

Decisions:
- By the pre-declared rule the best **non-binarized** pipeline is **`color_div31`**
  (dev CER 0.365). It is the reference that binarization (Stage 5) must beat.
- Binarization needs one channel. Its input will be **`lum_div31`**: within 0.005 of
  `color_div31` on real frames, the most robust in every stress condition (the brief's dim and
  shadow cases), and 3x faster.
- Noise under low light is now the largest remaining photometric error (dim + shadow: 0.751),
  which Stage 6 (denoising) targets.

Tests: `uv run pytest -q` -> 28 passed.

## Stage 5: binarization bake-off (2026-12-01)

Run on the **Windows lab machine** (Tesseract 5.4.0.20240606, OpenCV 5.0.0). Module
`src/docprep/binarize.py`; script `scripts/stage5_binarize.py --phase all` ->
`results/stage5_summary_{tune,eval,stress}_dev.json`, `results/stage5_fields_{tune,eval,stress}_dev.csv`,
`results/stage5_tuned_dev.json`, `results/stage5_decision_dev.json`.
Input: Stage 3 geometry (cached) -> Stage 4 `lum_div31` gray card. Evaluation is
goal-directed (Trier & Jain, 1995): a binarization is better if Tesseract reads more fields.

Protocol: tune on frame 05 of half the dev clips (175 frames, one phone per type alternating;
1,643 s); score tuned methods on frames 15 + 25 of all dev clips (700 frames, 7,004 fields;
1,658 s); stress on frame 15 of the tuning half (175 frames x dim / shadow / both; 1,380 s).

Tuned parameters (window w in px at 300 DPI). **6 of 7 optima lie on a grid edge** (flagged by
the script), so the external methods are not fully converged:

| Method | Tuned | Tune CER | On grid edge |
| :-- | :-- | :-- | :-- |
| otsu (per field) | n/a | 0.353 | n/a |
| adapt_mean | w 25, C 10 | 0.336 | C |
| adapt_gauss | w 41, C 5 | 0.315 | w |
| niblack | w 25, k -0.4 | 0.341 | k |
| sauvola | w 25, k 0.05 | 0.333 | k |
| wolf | w 15, k 0.1 | 0.324 | w, k |
| bradley | w 25, t 0.02 | 0.338 | t |

Eval (frames 15 + 25; reference `color_div31` = best non-binarized pipeline from Stage 4):

| Setting | Mean field CER [95% CI] | Exact | Diff vs `color_div31` [95% CI] |
| :-- | :-- | :-- | :-- |
| `color_div31` (reference) | 0.369 [0.342, 0.396] | 40.0% | n/a |
| `adapt_gauss` | 0.359 [0.332, 0.387] | 37.3% | -0.009 [-0.016, -0.003] |
| `tess_lep_otsu` (Tesseract `thresholding_method=1`) | 0.369 [0.341, 0.396] | 39.6% | +0.000 [-0.004, +0.005] |
| `wolf` | 0.371 [0.344, 0.399] | 36.7% | +0.002 [-0.004, +0.010] |
| `tess_otsu` (Tesseract default) | 0.374 [0.346, 0.402] | 39.7% | +0.005 [+0.001, +0.009] |
| `bradley` | 0.379 [0.351, 0.406] | 33.8% | +0.010 [+0.003, +0.017] |
| `sauvola` | 0.379 [0.352, 0.407] | 34.8% | +0.011 [+0.004, +0.017] |
| `adapt_mean` | 0.382 [0.355, 0.410] | 35.1% | +0.013 [+0.007, +0.020] |
| `niblack` | 0.389 [0.362, 0.417] | 33.0% | +0.021 [+0.014, +0.028] |
| `otsu` (per field) | 0.409 [0.381, 0.437] | 32.6% | +0.041 [+0.034, +0.048] |
| `tess_sauvola` (Tesseract `thresholding_method=2`) | 0.489 [0.461, 0.518] | 32.2% | +0.121 [+0.106, +0.136] |

Stress (frame 15, tuning half; mean field CER):

| Setting | dim | shadow | dim + shadow | mean |
| :-- | :-- | :-- | :-- | :-- |
| `tess_lep_otsu` | **0.411** | 0.370 | **0.723** | **0.501** |
| `tess_otsu` | 0.437 | 0.365 | 0.750 | 0.517 |
| `color_div31` (reference) | 0.475 | 0.366 | 0.763 | 0.535 |
| `tess_sauvola` | 0.431 | 0.469 | 0.725 | 0.541 |
| `niblack` | 0.486 | 0.396 | 0.753 | 0.545 |
| `otsu` | 0.486 | 0.400 | 0.781 | 0.556 |
| `adapt_mean` | 0.532 | 0.384 | 0.798 | 0.572 |
| `wolf` | 0.549 | 0.373 | 0.802 | 0.575 |
| `sauvola` | 0.564 | 0.387 | 0.821 | 0.591 |
| `adapt_gauss` | 0.624 | **0.360** | 0.838 | 0.607 |
| `bradley` | 0.615 | 0.384 | 0.839 | 0.612 |

Paired comparisons (computed from the field CSVs with `docprep.evaluation.paired_diff`):
- `adapt_gauss - tess_lep_otsu` (eval): -0.010 [-0.017, -0.003]
- Exact-match rate, `adapt_gauss - color_div31` (eval): -0.027 [-0.038, -0.017]. Lower mean CER
  but fewer fully correct fields (share of fields with 0 < CER <= 0.2: 16.6% vs 13.8%).
- By field type (eval mean CER, `color_div31` / `adapt_gauss` / `tess_lep_otsu`): text 0.381 /
  0.351 / 0.383; numeric and dates 0.353 / 0.369 / 0.351; alphanumeric 0.358 / 0.367 / 0.356.
- By capture condition `adapt_gauss - color_div31` is -0.007 to -0.013, no single CI below 0.
- vs `color_div31` under stress: `adapt_gauss` dim +0.149 [+0.122, +0.175], dim + shadow
  +0.074 [+0.056, +0.093], shadow -0.006 [-0.019, +0.006]; `tess_lep_otsu` dim -0.064
  [-0.084, -0.046], dim + shadow -0.040 [-0.054, -0.028], shadow +0.003 [-0.005, +0.012].
- Mean binarization time per card (ms, Windows, 15 workers in parallel): otsu 1.3,
  adapt_mean 5.8, adapt_gauss 23, bradley 60, niblack 64, sauvola 74, wolf 90; Tesseract
  internal modes add nothing outside Tesseract.

Outcome of the pre-declared rule (`results/stage5_decision_dev.json`): recommended
`adapt_gauss` (better than runner-up `tess_lep_otsu` with CI below 0, so the stress tie-break
did not apply), applied in the pipeline (CI vs `color_div31` below 0).

Conflict: the rule looked at stress robustness only in a tie. `adapt_gauss` is the least robust
method under low light (dim +0.149), which is a condition named in the brief, and reads fewer
fields exactly; `tess_lep_otsu` ties the reference on real frames and is the most robust under
every stress. **Decision pending** (see below).

Tests: `uv run pytest -q` -> 32 passed.

### Stage 5 decision: deferred to Stage 6 (decided 2026-12-01, before any Stage 6 run)

The thresholding choice is deferred to Stage 6, because denoising may remove the cause of
`adapt_gauss`'s low-light failure (sensor noise turned into specks). Rule declared now, before
any Stage 6 data exist:

- Candidates: `adapt_gauss` (re-tuned with w in {41, 61, 81}, since its optimum w 41 was on
  the grid edge) and `tess_lep_otsu`, each with and without Stage 6's selected denoiser.
  Reference: `color_div31` with the same denoising choice.
- **Real-frame non-inferiority:** on the eval frames (15 + 25), the paired CER difference to
  the reference must have an upper 95% bound below +0.010.
- **Robustness:** in each stress condition (dim, shadow, dim + shadow) the paired difference
  to the reference must also have an upper 95% bound below +0.010.
- Among candidates meeting both, the lowest mean of four CERs (eval, dim, shadow,
  dim + shadow; equal weight) wins. If none qualifies, the pipeline applies no external
  binarization (Tesseract's internal thresholding on the normalized image).
- The exact-match rate is reported alongside, but is not part of the rule.

## Stage 6: denoising and the final thresholding decision (2026-12-01)

Run on the **Windows lab machine** (Tesseract 5.4.0.20240606, OpenCV 5.0.0). Module
`src/docprep/denoise.py`; script `scripts/stage6_denoise.py --phase all` ->
`results/stage6_summary_{select,final}_dev.json`, `results/stage6_fields_{select,final}_dev.csv`,
`results/stage6_selected_dev.json`, `results/stage6_decision_dev.json`.
Order: rectified colour card -> [stress] -> denoiser -> Stage 4 normalisation -> pipeline.

Phase A, select (frame 05, tuning half, 175 frames; real / dim / dim + shadow; 2,190 s).
Denoiser score = mean CER over `color_div31`, `tess_lep_otsu`, `ag41` and the three
conditions: none 0.500, median3 0.442, **bilateral 0.419**, nlm 0.476 -> **bilateral** selected.
Adaptive Gaussian window: w 41 best with bilateral (0.439; w 61 0.472, w 81 0.519).
Despeckling (6 px) adopted for adaptive Gaussian (0.514 vs 0.569 without, no denoiser).

Phase B, final (real: frames 15 + 25, 695 frames with fields; stress: frame 15 of the tuning
half, 173 frames; 1,661 s). Mean field CER:

| Setting | Real | Dim | Shadow | Dim + shadow | Mean of 4 |
| :-- | :-- | :-- | :-- | :-- | :-- |
| `color_div31` (reference, no denoiser) | 0.369 | 0.475 | 0.366 | 0.763 | 0.493 |
| `tess_lep_otsu` | 0.369 | 0.411 | 0.370 | 0.723 | 0.468 |
| `ag41_despeckle` | 0.357 | 0.534 | 0.358 | 0.800 | 0.512 |
| `color_div31` + bilateral (reference) | 0.380 | 0.407 | 0.389 | 0.644 | 0.455 |
| `tess_lep_otsu` + bilateral | 0.378 | 0.396 | 0.393 | 0.578 | 0.436 |
| `ag41_despeckle` + bilateral | 0.364 | 0.415 | 0.370 | 0.670 | 0.455 |

Paired difference to the reference with the same denoiser (mean [95% CI]; rule limit:
upper bound < +0.010 in all four conditions):
- `tess_lep_otsu`: real +0.000 [-0.004, +0.005], dim -0.064 [-0.084, -0.046], shadow +0.003
  [-0.005, **+0.012**], both -0.040 [-0.054, -0.028] -> fails (shadow).
- `ag41_despeckle`: real -0.011 [-0.018, -0.005], dim +0.059 [+0.037, **+0.080**],
  shadow -0.009, both +0.037 -> fails.
- `tess_lep_otsu` + bilateral: real -0.002 [-0.006, +0.002], dim -0.011 [-0.022, -0.000],
  shadow +0.003 [-0.006, **+0.013**], both -0.066 [-0.082, -0.052] -> fails (shadow).
- `ag41_despeckle` + bilateral: real -0.016 [-0.022, -0.009], dim +0.008 [-0.006, **+0.022**],
  shadow -0.020, both +0.025 [+0.012, +0.040] -> fails.

**Thresholding decision (by the rule declared after Stage 5): no candidate qualifies, so the
pipeline applies no external binarization.** Tesseract thresholds the normalised image itself.
Full reasoning: `docs/threshold_decision.md`.

Bilateral effect on the reference (paired, from the summary): real **+0.011** [+0.007, +0.016],
shadow +0.023 [+0.014, +0.032], dim -0.069 [-0.090, -0.048], dim + shadow -0.119
[-0.140, -0.100]. On real frames it costs accuracy in every capture condition except partial
(table +0.010, keyboard +0.012, hand +0.012, clutter +0.015, partial +0.006 ns; from the
fields CSV). Exact-match rate on real frames: 40.0% without, 39.2% with.

Pipeline output of the Stage 6 rules: `color_div31` + bilateral (lowest mean of four, 0.455).
Because bilateral costs +0.011 on real frames, a noise-gated variant is tested next (6b).

### Stage 6b rule (declared 2026-12-01, before the full dev run of `scripts/stage6b_gated_denoise.py`)

Gated denoising applies bilateral only if the estimated noise of the rectified gray card
(Immerkaer, 1996) exceeds a threshold t. No new OCR is needed: Stage 6 already read every
final frame with and without bilateral.
- t is set **without OCR results**, on the tuning frames (frame 05, tuning half): the value
  that best separates noisy cards (dim, dim + shadow) from clean ones (real, shadow), by
  balanced accuracy.
- Adopt gating if, for `color_div31`, (a) on real frames the paired difference gated minus
  no-denoiser has an upper 95% bound below +0.005, and (b) its mean of the four CERs is below
  that of always-on bilateral (0.455). Otherwise the pipeline stays `color_div31` + bilateral.
- Caveat stated in advance: the stress noise is synthetic Gaussian noise; real low-light
  noise is tested in Stage 8 (MIDV-2019).

Tests: `uv run pytest -q` -> 35 passed.

### Stage 6b result: noise-gated denoising adopted (2026-12-01)

`scripts/stage6b_gated_denoise.py` on the Windows lab machine (158 s, no OCR) ->
`results/stage6b_summary_dev.json`, `results/stage6b_noise_dev.csv`.
- Threshold from the 175 tuning frames: **denoise if sigma > 1.762** (Immerkaer estimate on
  the rectified gray card); it separates clean from noisy tuning cards perfectly (balanced
  accuracy 1.000).
- On the final frames the gate fires on 0% of real and shadow cards and on 100% of dim and
  dim + shadow cards.
- Scope: only frames whose card was located (6,933 real fields and 1,726 per stress condition;
  the 71 real fields on frames without geometry score 1.0 in every setting and are left out),
  so absolute CERs are slightly lower than in the Stage 6 table. Paired comparisons are not
  affected.

| Setting | Real | Dim | Shadow | Dim + shadow | Mean of 4 |
| :-- | :-- | :-- | :-- | :-- | :-- |
| `color_div31` | 0.362 | 0.472 | 0.363 | 0.762 | 0.490 |
| `color_div31` + bilateral | 0.373 | 0.404 | 0.386 | 0.643 | 0.451 |
| **`color_div31` + gated bilateral** | **0.362** | **0.404** | **0.363** | **0.643** | **0.443** |
| `tess_lep_otsu` | 0.362 | 0.408 | 0.366 | 0.722 | 0.465 |
| `tess_lep_otsu` + bilateral | 0.371 | 0.393 | 0.389 | 0.576 | 0.432 |
| `tess_lep_otsu` + gated bilateral | 0.362 | 0.393 | 0.366 | 0.576 | 0.424 |

Paired, gated vs always-on bilateral: real -0.011 [-0.016, -0.007], shadow -0.023
[-0.033, -0.014], dim and dim + shadow identical. Gated vs no denoiser: real 0.000, dim -0.069
[-0.090, -0.048], dim + shadow -0.120 [-0.141, -0.099].

Rule check: (a) real-frame upper bound +0.000 < +0.005 and (b) mean of four 0.443 < 0.455 ->
**gating adopted**.

**Frozen preprocessing pipeline after Stage 6:** locate + rectify (Stage 3) -> noise-gated
bilateral filter (sigma > 1.762) -> background division on each colour channel, 31 px
(Stage 4) -> field crop -> Tesseract (its own thresholding; no external binarization).

Observations for later stages (not decisions):
- Leptonica adaptive Otsu with gated bilateral has the lowest mean of four (0.424), but it was
  ruled out by the Stage 6 rule (shadow upper bound +0.012). It stays the recommended method
  when a binary image is required.
- The gate never fires on real MIDV-500 frames, so on this data its benefit is shown only
  under synthetic noise. Stage 8 tests it on real low light (MIDV-2019).

## Stage 7: field-level OCR configuration (2026-12-01)

Run on the **Windows lab machine** (Tesseract 5.4.0.20240606). Modules `src/docprep/pipeline.py`
(frozen preprocessing) and `src/docprep/fieldocr.py`; script `scripts/stage7_fieldocr.py
--phase all` -> `results/stage7_summary_{screen,confirm}_dev.json`,
`results/stage7_fields_{screen,confirm}_dev.csv`, `results/stage7_combined_dev.json`.
Preprocessing is fixed; only the way Tesseract reads each crop changes. `base` = --psm 7 on the
colour crop (= Stage 6 output).

Dictionaries off (`load_system_dawg`, `load_freq_dawg`) was dropped before the run: on
Tesseract 5 these are init-only, and passed with `-c` or a config file they gave identical
output on every field of a 3-type pilot (`--print-parameters` still showed them on).

Screen (frame 05, tuning half, 175 frames; real + dim; 499 s). Paired difference to `base`:

| Option | Real [95% CI] | Dim [95% CI] | Screen |
| :-- | :-- | :-- | :-- |
| `whitelist` (digits . - / on numeric fields) | -0.002 [-0.004, +0.001] | +0.000 [-0.002, +0.004] | fail |
| `psm13` (raw line) | -0.010 [-0.021, +0.001] | -0.017 [-0.028, -0.006] | **pass** |
| `scale40` | +0.009 [-0.001, +0.019] | +0.004 [-0.004, +0.013] | fail |
| `scale60` | +0.016 [+0.005, +0.028] | +0.021 [+0.011, +0.031] | fail |
| `border` (10 px white) | +0.010 [-0.003, +0.023] | +0.018 [+0.004, +0.034] | fail |
| `ensemble` (colour vs Leptonica adaptive Otsu, keep higher confidence) | -0.015 [-0.022, -0.009] | -0.019 [-0.026, -0.013] | **pass** |

Confirm (real: frames 15 + 25, 7,004 fields; stress: frame 15 of the tuning half; 767 s).
`combined` = `psm13` + `ensemble`:

| Setting | Real | Dim | Shadow | Dim + shadow | Mean of 4 |
| :-- | :-- | :-- | :-- | :-- | :-- |
| `base` | 0.369 | 0.407 | 0.366 | 0.644 | 0.447 |
| **`combined`** | **0.355** | **0.374** | **0.356** | **0.537** | **0.405** |

`combined - base`: real -0.014 [-0.018, -0.009], dim -0.033 [-0.044, -0.022], shadow -0.011
[-0.020, -0.002], dim + shadow -0.107 [-0.123, -0.092]. On real frames it is better in every
capture condition (table -0.011, keyboard -0.012, hand -0.018, clutter -0.013, partial -0.016;
all CIs below 0). Rule: real upper bound -0.009 < +0.005 and mean of four 0.405 < 0.447 ->
**`combined` adopted**.

Exact-match rate, `combined - base`: real -0.008 [-0.016, +0.000], dim +0.000, shadow -0.021
[-0.038, -0.006], dim + shadow +0.012 [-0.002, +0.027]. The ensemble keeps the Leptonica
reading for 41% of fields in every condition.

Observation, not a decision (found on the confirm frames, so not acted on here). By field type on
real frames, `combined - base`: text fields (4,981) CER -0.023 [-0.029, -0.017], exact +0.005
[-0.005, +0.015]; numeric/date fields (2,023) CER +0.008 [+0.001, +0.016], exact **-0.040**
[-0.055, -0.025]. The gain comes from names and other text; on numbers the new
configuration drops or swaps single characters more often. Routing numeric fields to `base`
is a candidate for future work; it would need fresh frames to evaluate. Stage 8 reports
results by field type.

**Frozen reading configuration:** `--psm 13` on the colour crop and on the gray crop with
`thresholding_method=1`; keep the reading with the higher mean word confidence
(`docprep.fieldocr.FINAL_OPTIONS`).

Tests: `uv run pytest -q` -> 39 passed.

## Stage 8: final test, run once (2026-12-02)

Run once on the **Windows lab machine** (Tesseract 5.4.0.20240606, OpenCV 5.0.0, 2,023 s,
not a forced re-run). Script `scripts/stage8_final_test.py --final-test-run` ->
`results/stage8_summary_test.json`, `results/stage8_fields_{midv500,stress,midv2019}_test.csv`,
`results/stage8_frames_*_test.csv`, `results/geometry_test.json`.
Frozen pipeline: locate (Stage 3) -> noise-gated bilateral (sigma > 1.762, 6b) -> background
division per colour channel (Stage 4) -> `--psm 13` colour / Leptonica confidence ensemble
(Stage 7). Blur gate threshold 70.5 (Stage 3).

Data: the 14 held-out test types. MIDV-500: all 420 test frames (10 clips x 3 frames).
Stress: frame 15 of every test clip (140 frames) x dim / shadow / dim + shadow. MIDV-2019:
the same 14 types, 4 clips each (low light and strong distortion, Galaxy S10 and iPhone XS
Max, 2160 x 3840), 3 frames per clip = 168 frames; downloaded with
`scripts/stage2_download.py --dataset midv2019` (`results/stage2_download_midv2019.json`).

### Scoring correction (found after the run; no OCR re-run)

`29_irn_drvlic` scored 1.0 under every setting. All 7 of its "Latin" fields have the ground
truth `*`, a placeholder MIDV-500 uses for Persian-script text; the Latin-script check let it
through because `*` contains no letters. Fields whose ground truth contains no letter or digit
are therefore excluded by `scripts/stage8_rescore.py` -> `results/stage8_summary_test_rescored.json`.
That drops the `*` fields of `29_irn_drvlic` and one lone `-` (empty-field marker) of
`13_deu_drvlic_old`: 224 of 4,082 MIDV-500 field instances, 225 per stress condition,
96 of 1,740 MIDV-2019 instances. The as-run numbers remain in `stage8_summary_test.json`.
On dev the same placeholders affect 4 of 19 fields of `18_dza_passport` and one `-` field
each of `35_nor_drvlic` and `36_pol_drvlic`. They score about 1.0 under every setting, so
dev comparisons are unaffected; absolute dev CERs are slightly inflated.
**The corrected numbers below are the headline results.**

### MIDV-500 test (corrected; 3,858 fields, 140 clips)

| Setting | Mean field CER [95% CI] | Exact |
| :-- | :-- | :-- |
| `raw_full` (Tesseract on the raw photo; "before") | 0.636 [0.587, 0.686] | 17.4% |
| `oracle_base` (annotated corners, colour, --psm 7) | 0.366 [0.327, 0.403] | 38.3% |
| `abl_no_preproc` (located card, no denoising / division, --psm 7) | 0.360 [0.323, 0.402] | 40.9% |
| **`final`** | **0.329 [0.294, 0.371]** | **41.1%** |

Paired differences (corrected): `final - raw_full` **-0.306 [-0.353, -0.259]** (exact +23.7
points [+19.8, +27.3]); `final - oracle_base` -0.036 [-0.059, -0.010]; `final - abl_no_preproc`
-0.030 [-0.039, -0.023].
Ablations (variant - final): Stage 1 geometry instead of Stage 3 +0.400 [+0.362, +0.437];
annotated corners instead of located ones +0.007 [-0.019, +0.029] (geometry at the annotation
level); no background division +0.011 [+0.006, +0.015]; Stage 6 reading (--psm 7 colour)
instead of Stage 7 +0.010 [+0.003, +0.017]; no gate +0.000 (the gate never fired on MIDV-500).
As-run (uncorrected) for reference: `final` 0.365, `raw_full` 0.650, `final - raw_full`
-0.285 [-0.331, -0.239].

By capture condition (`final` / `raw_full`): table 0.227 / 0.558, keyboard 0.303 / 0.729,
hand 0.278 / 0.492, clutter 0.397 / 0.703, partial 0.490 / 0.720. By field type: numeric
0.307 / 0.678, text 0.338 / 0.620. Every one of the 13 scoreable test types improves; the
range is `49_usa_ssn82` 0.113 (raw 0.775) to `02_aut_drvlic_new` 0.471 (raw 0.727).
Card located on 98.3% of frames. Blur gate: rejects 4.4% of frames; `final` CER 0.347 on
kept frames vs 0.916 on rejected ones (as-run scoring).

### Synthetic stress on test (corrected; 1,336 fields per condition)

| Condition | `abl_no_preproc` | `final` | Difference |
| :-- | :-- | :-- | :-- |
| Dim | 0.453 | 0.331 | -0.122 [-0.150, -0.095] |
| Shadow | 0.437 | 0.316 | -0.120 [-0.140, -0.101] |
| Dim + shadow | 0.779 | 0.486 | -0.294 [-0.330, -0.261] |

Ablations under stress (variant - final): no gate: dim +0.008 [-0.003, +0.018],
dim + shadow +0.137 [+0.114, +0.161]. No division: dim +0.015, shadow +0.075 [+0.061, +0.088],
dim + shadow +0.068. Stage 6 reading: dim +0.024, shadow +0.006 (ns), dim + shadow +0.112.
These replicate the dev findings.

### MIDV-2019 test types (corrected; 1,644 fields, 56 clips)

| Subset | `raw_full` | `oracle_base` | `final` | `final - raw_full` | `final - oracle_base` |
| :-- | :-- | :-- | :-- | :-- | :-- |
| All | 0.721 | 0.487 | **0.452** | -0.269 [-0.338, -0.202] | -0.035 [-0.081, +0.015] |
| Low light (LG, LX) | 0.806 | 0.689 | **0.614** | -0.192 [-0.273, -0.119] | **-0.075 [-0.123, -0.025]** |
| Strong distortion (DG, DX) | 0.637 | 0.286 | **0.290** | -0.347 [-0.446, -0.242] | +0.004 [-0.068, +0.088] |

On real low light, the parts that help are background division (no division +0.022
[+0.012, +0.035]), the Stage 7 reading (+0.049 [+0.022, +0.081]) and located geometry
(Stage 1 geometry +0.161). Under strong distortion, Stage 1 geometry fails (+0.602) and
Stage 3 geometry matches the annotated corners. By phone (as-run): low light Galaxy S10 0.654,
iPhone XS Max 0.612; distortion 0.380 and 0.276.

**The noise gate never fired on real low-light photos.** Estimated noise on the rectified
300 DPI card (from `stage8_frames_midv2019_test.csv`): low light median 0.57, 90th percentile
1.07, max 1.24, all below the 1.762 threshold. The synthetic dim set measured 3.0-4.0.
Modern phones denoise in camera, and resampling a 4K frame to 300 DPI averages out
what remains, so real low light shows up as low contrast and blur, not Gaussian noise. The
gate's benefit is therefore shown only for synthetic noise; whether bilateral filtering would
help these real low-light cards was not measured.

### Other observations

- The Stage 7 observation that the new reading hurts numeric fields did **not** replicate on
  test. `final - abl_base_reading` (as-run): numeric -0.002 [-0.009, +0.005], exact +0.003
  (ns); text -0.013 [-0.022, -0.005], exact -0.018 [-0.031, -0.004].
- Time per frame (mean, Windows, 15 frames processed in parallel, so per-frame times are
  inflated): locate 0.83 s, preprocess 0.30 s, reading 5.73 s (the ensemble reads each field
  twice), total 6.86 s.
- Low light remains the weakest condition (0.614). The remaining error there is mostly low
  contrast and motion blur, which none of the preprocessing stages targets.

Tests: `uv run pytest -q` -> 41 passed (adds a test for `Field.scoreable`).

## Stage 9: deliverables (2026-12-02)

- **CLI** `src/docprep/cli.py` (`uv run docprep read PHOTO --doctype TYPE|auto [--out DIR]
  [--json]`, `uv run docprep doctypes`): frozen pipeline on one photo. It prints every
  scoreable field with confidence and the reading that won, warns when sharpness is below
  70.5, and writes `rectified.png`, `prepared.png` and `fields.json`. `--doctype auto`
  tries every template and keeps the best masked-template match.
- `Template` now records the folder it was loaded from, and `geometry` uses it, so
  `--templates DIR` works. Behaviour with the default folder is unchanged (same corners and
  score on a check frame).
- **Figures** `scripts/make_stage9_figures.py`:
  `results/figures/stage9_results.png` (before/after CER by condition, from
  `results/stage8_summary_test_rescored.json`) and `results/figures/stage9_before_after.png`
  (two test photos: MIDV-500 `16_deu_passport_new/HS16_15`, MIDV-2019 `LX16_15`; raw photo,
  prepared card and readings). The figures were generated in Claude's cloud workspace from
  the Windows result files and the same data frames; the readings in the gallery come from
  Tesseract 5.3.4 there and may differ slightly from the Windows build.
- **README** rewritten from `results/` only: test results, pipeline, thresholding decision,
  per-step contributions on test, protocol, quick start, how to reproduce each stage,
  limitations.
- Tests: `uv run pytest -q` -> 44 passed (adds `tests/test_cli.py`).

## Phase A: public release (2026-12-19)

Goal: make the finished project easy to see and try. No pipeline code or result changed.
- **License** MIT (`LICENSE`), with a note that MIDV data keeps its own terms.
- **CI** `.github/workflows/tests.yml`: Ubuntu, apt Tesseract, `uv sync --locked`,
  `uv run pytest -q` on every push. The suite needs only the bundled sample frame
  (checked in the cloud workspace: 48 passed with no dataset present).
- **Demo** `space/app.py` (Gradio) over `space/demo_core.py` (no Gradio import, unit-tested in
  `tests/test_space.py`). Shows the detected outline, the straightened card, the cleaned card,
  the fields, and plain Tesseract on the raw photo as the "before".
  `scripts/build_space.py` builds the deployable bundle in `dist/space/`: the app, a Dockerfile
  a copy of `src/docprep`, the 50 templates and six example photos from
  test-split types (`15_deu_id_old` HA, `24_fin_id` KA, `07_chl_id` CS, `16_deu_passport_new` TA,
  MIDV-2019 `DG21_15` and `LX24_15`), about 63 MB. It is pushed as its own repository
  (`docprep-demo`) and served by Railway's free plan.
- **Hosting.** Hugging Face now requires a paid plan for Gradio Spaces on CPU (402 on create),
  and Render's free tier asked for a card and offers 0.1 CPU, so the demo runs on Railway's
  free plan (no card, up to 1 vCPU / 0.5 GB): https://docprep-demo-production.up.railway.app. Measured in the cloud workspace, one read
  peaks at 330-370 MB before Gradio, `auto` (50 templates) at 414 MB and about 24 s. So with
  `DOCPREP_LOW_MEMORY=1` (set in the Dockerfile) the demo hides `auto`, serves one request at a
  time, and shrinks photos to at most 1920 px. On the MIDV-2019 example `DG21_15` this gives
  the same 6/8 exact fields as full resolution.
- **README** badges, one-line headline, `docs/demo.png` (`scripts/make_demo_figure.py`:
  MIDV-2019 `DG21_15`, raw Tesseract finds no text, the pipeline reads 5 of 8 fields exactly;
  Tesseract 5.3.4 in the cloud workspace).
- **Open issue found while picking examples:** `19_esp_drvlic` `TS19_15` is located with
  template match 0.854 but every field reads as noise. To investigate in Phase B (likely
  field boxes or orientation on that template).
- **Wrong document type warning.** A German driving licence read with the `15_deu_id_old`
  template matched at 0.006 and returned 0/9 fields without any hint. The demo now warns when
  the match is below 0.15 (correct matches on the six examples score 0.45-0.89).
- Tests: 48 passed (adds 3 demo tests).

## Phase B (started 2026-12-19): benchmark against modern OCR engines

Goal: test whether the pipeline also helps deep-learning OCR and a vision-language model, and
what each costs. Rules are in `docs/PHASE_B.md`, written before any engine was run.
- **`scripts/pack_for_kaggle.py`** packs the evaluation frames for a private Kaggle dataset:
  camera photo, straightened card, cleaned card (colour and gray), located corners, timing, and
  the scoreable fields with their boxes and true values (`frames.jsonl`, `MANIFEST.json`).
  Sets: dev (frame 15 of every dev clip, 350 frames), test (all 420 frames), MIDV-2019 test
  types (168 frames). Output `dist/kaggle/` and `dist/docprep-bench.zip` (git-ignored).
  `--verify-only` re-checks that every file exists and every box lies inside its card.
- **Check on real frames** (3 frames of `07_chl_id`, 30 fields): Tesseract final reading on the
  packed JPEG cards gives field CER 0.083, on the in-memory cards 0.086; 3 of 30 fields differ.
  Only the packing was checked here (a test-split type, 3 frames); nothing was tuned and it is not a result.
- **`19_esp_drvlic` stays untouched** until after the test run (test split; see PHASE_B.md).
- Tests: 5 new (`tests/test_pack.py`), all pass; the rest of the suite that runs without the
  dataset is unchanged and green.
- **`src/docprep/bench.py` and `notebooks/phase_b_benchmark.ipynb`** (engines notebook). The module
  scores any number of settings on the same packed fields (`run_settings`), gives the paired
  preprocessing effect with the verdict of rule 1 (`summarise`, `effect_label`), per-field
  latency (median, p95) and GPU memory, and checks Tesseract against Stage 8
  (`compare_to_reference`). 8 tests (`tests/test_bench.py`); suite 49 passed without the dataset.
  The notebook ran end to end in the cloud workspace on 2 packed frames with Tesseract and
  EasyOCR (CPU); docTR and PaddleOCR could not be tried there (model downloads blocked), so
  their first run is on Kaggle, with a self-test cell that prints a few readings per engine and
  a failure in one engine does not stop the others. No benchmark number exists yet.
- **Dev run 1 (Kaggle T4, 2026-12-19)**; numbers in `results/phase_b/dev_run1_compact.json` and
  `results/phase_b/reproduction_check_run1.json`.
  - *Rule 4 passed.* Tesseract on the packed cards: `final` 0.341 [0.287, 0.396] against Stage 8
    0.329; `card_raw` 0.361 [0.307, 0.418] against Stage 8 `abl_no_preproc` 0.360 (both inside
    the CI; 140 test frames, every 3rd).
  - *Dev, 350 frames, 3398 fields, field CER on `card_raw` -> `card_prep`:* docTR parseq
    0.210 -> 0.206, docTR crnn 0.209 -> 0.213, EasyOCR 0.454 -> 0.468, Tesseract 0.380 -> 0.366
    (frozen `final` reading: 0.358).
  - *Paired effect of the preprocessing, by rule 1:* helps Tesseract (-0.014 [-0.020, -0.008];
    `final` -0.021) and docTR parseq (-0.005 [-0.008, -0.002]); hurts docTR crnn (+0.003
    [0.001, 0.006]) and EasyOCR (+0.014 [0.010, 0.018]). Every effect is within 0.021 CER.
  - *Same crops, different recogniser:* docTR 0.206-0.213 against Tesseract 0.358-0.380, a gap
    about 7 times larger than any preprocessing effect, at a median 4.7 ms (crnn) / 19.6 ms
    (parseq) against 116 ms (Tesseract base) and 230 ms (`final`) per field.
  - *Reading:* once the card is found and straightened, the cleaning step (denoise + background
    division) is worth at most about 0.02 CER on dev, and only for some engines; the large gain
    over raw photos comes from locating and straightening (Stage 8: raw page 0.636 -> located card,
    no cleaning 0.360 -> final 0.329). The recogniser choice matters more than the cleaning.
  - *Caveats.* Recognition-only on padded crops: EasyOCR's number (0.454-0.468) says little about
    EasyOCR in general, only about this adapter. Dev is frame 15 of each dev clip, so dev and
    test CERs are not comparable with each other. PaddleOCR failed (the package had not been
    installed); it now runs in its own virtual environment via `scripts/bench_paddle.py`.
    GPU memory: torch peak allocation 120-160 MB for the three torch engines (EasyOCR 802 MB by
    `nvidia-smi`, which includes the CUDA context). The Tesseract row's `device: gpu` is a
    labelling slip (fixed in the notebook); Tesseract runs on the CPU.
- **Dev run 2 (fresh Kaggle session, same pack, 2026-12-19)**: `results/phase_b/dev_run2_compact.json`.
  All nine settings give the same mean CER, CI and exact-match rate as run 1 (the metric is
  deterministic); median per-field latency differs by at most 7.3% between sessions. The Rule 4
  check repeated with identical numbers. PaddleOCR again missing: that session ran the older
  notebook, in which Paddle was never installed. The current notebook installs it (CPU build,
  separate process), because Paddle's GPU build needs `libnvToolsExt.so.1`, which Kaggle's image
  lacks; a Paddle-only run follows. In run 1 the CPU Paddle self-test read the first four test
  fields correctly (e.g. `Shqiptare/Albanian`), 350 dev frames took 745 s on CPU.
- **Dev benchmark complete: five engines** (`results/phase_b/dev_run1_compact.json`,
  `dev_run2_compact.json`, `dev_paddle_compact.json`). PaddleOCR (CPU, recognition only,
  `PP-OCRv5_server_rec`): CER 0.208 [0.176, 0.242] on `card_raw`, 0.219 [0.186, 0.252] on
  `card_prep`; effect +0.011 [0.008, 0.014], so rule 1 says "hurts"; median 96 ms per field on the
  CPU (not comparable with the GPU engines).
  - Preprocessing (denoise + background division) on dev, by rule 1: helps Tesseract and docTR
    parseq; hurts EasyOCR, docTR crnn and PaddleOCR. The absolute effect never exceeds 0.021 CER.
  - Best recognisers on the same crops: docTR parseq 0.206 (cleaned), PaddleOCR 0.208 (not
    cleaned), docTR crnn 0.209 (not cleaned); all clearly ahead of Tesseract 0.358-0.380 and
    EasyOCR 0.454-0.468 (CIs do not overlap between these two groups).
  - Possible reading, **not tested**: the cleaning was designed and tuned for Tesseract; recognisers
    trained on natural images with augmentation may not need it or may lose cues from it.
  - Still to do before the single test run: Qwen2.5-VL-3B (own notebook) and the whole-photo
    comparison of Phase B (raw photo through a detector + recogniser against our pipeline + the same
    recogniser).
- **Whole-photo comparison built (2026-12-19)**: `notebooks/phase_b_whole_photo.ipynb`,
  `bench.PageSetting` / `run_page_settings` / `page_cer` / `boxes_to_text`, 5 new tests (14 in
  `tests/test_bench.py`). Rules 7-10 added to `docs/PHASE_B.md` before any result exists. Local
  smoke test on 5 sample frames ran EasyOCR and Tesseract end to end (those 5 numbers are not
  results); docTR's page predictor is first exercised on Kaggle. Not run on dev yet.
- **Whole-photo comparison, dev run 1 (Kaggle T4, 2026-12-19)**: `results/phase_b/dev_page_run1_compact.json`
  (350 dev frames, 342 located, 3398 fields on all frames; page-level best-substring score, not
  comparable with the crop table). CER on `raw` / `card_raw` / `card_prep`:
  docTR parseq 0.181 / 0.219 / 0.210; docTR crnn 0.186 / 0.225 / 0.218; EasyOCR 0.352 / 0.351 /
  0.365; Tesseract psm 3 0.681 / 0.415 / 0.339. Rule-1 style verdict of the end-to-end effect
  (`card_prep - raw`): **helps Tesseract** (-0.343 [-0.379, -0.307]); **hurts** docTR parseq
  (+0.029 [0.018, 0.041]), docTR crnn (+0.032 [0.021, 0.043]) and EasyOCR (+0.014 [0.003, 0.024]).
  On found frames only the picture is the same (docTR +0.027 / +0.030, Tesseract -0.350), so the 8
  unlocated frames do not explain it. Finding and straightening alone (`card_raw - raw`): helps
  Tesseract (-0.267), hurts docTR (+0.036 / +0.038), not distinguishable from zero for EasyOCR.
  Cleaning alone (`card_prep - card_raw`) on the whole card: helps Tesseract (-0.076), docTR parseq
  (-0.009) and crnn (-0.007), hurts EasyOCR (+0.014); on the crop benchmark the same step
  hurt crnn. Median ms per image (GPU for docTR/EasyOCR, CPU for Tesseract): docTR 288-422,
  EasyOCR 573-1180, Tesseract 690-1130; pipeline time recorded at packing 2407 ms median
  (parallel CPU workers, indicative only).
  - **Correction to the Stage 9 / crop-benchmark reading.** The earlier statement that the large gain
    over raw photos comes from locating and straightening holds for **Tesseract** (a layout-based
    engine that is lost on a tilted photo, 0.681), and not for docTR or EasyOCR, which find tilted
    text themselves: for them the pipeline, as it stands, makes the whole-photo score slightly worse.
  - **Caveats, none tested yet.** (1) The page score rewards extra text (rule 11 control added).
    (2) docTR reads the raw photo at its native resolution, while `card_raw` is the card resampled to
    1011 px (in the one sample frame looked at, the card spans about 875 px of the photo, so it is upsampled) and warped: the interpolation may cost
    detail. (3) Dev uses one frame per clip. Control run on dev, with page texts saved, is next.
- **Whole-photo dev run 2 (2026-12-19)**: `results/phase_b/dev_page_run2_compact.json`. A repeat of
  run 1 with the same (old) notebook, repo commit 75749459; it was **not** the chance-control run,
  because the control code had not been pushed to GitHub (the notebook clones the repo). All 12
  CERs, CIs, exact-match rates and 12 effect verdicts are identical to run 1 (checked by script);
  median latency differs by at most 1.9%. The chance control (rule 11) is still to be run.
- **Whole-photo chance control, dev (Kaggle T4, 2026-12-20)**: `results/phase_b/dev_page_run3_control_compact.json`
  (repo commit b221c2ee, all four engines). CERs, CIs, exact rates and the 12 effect verdicts are
  identical to run 1 (third identical run); median latency differs by at most 7.4% (Tesseract, CPU).
  Chance floor (CER of the fields against another document type's page text, same setting):
  docTR crnn 0.529 / 0.556 / 0.535 and parseq 0.532 / 0.551 / 0.533 on `raw` / `card_raw` /
  `card_prep`; EasyOCR 0.576 / 0.575 / 0.588; Tesseract 0.868 / 0.639 / 0.591. Median page text
  (characters), docTR crnn / parseq: raw 235 / 239, card_raw 204 / 207, card_prep 215 / 215.
  - Reading. The floor is far above every real CER (docTR 0.18-0.22 against about 0.53), so the
    engines do read the fields. Tesseract on the raw photo (19 characters, CER 0.681 against a floor
    of 0.868) barely reads at all; the "pipeline helps Tesseract" result stands.
  - For docTR the raw photo's floor is lower than the card's (more text, more luck). **Corrected
    numbers are in the diagnostics entry below**; an estimate made here from the first control
    run (a 0.011 inflation of the card floors, and shares of 44% / 23%) was wrong and is withdrawn:
    the recomputation on found frames moves no floor by more than 0.002.
  - The control as run scored and paired frames where the pipeline did not find the card (empty
    card text). `bench.null_control_rows` now uses found frames only, and the notebook prints the
    floor next to the CER on found frames. `scripts/page_diagnostics.py` recomputes the floor and
    splits the end-to-end effect from two files the notebook writes (`fields_dev_page_*.csv`,
    `page_texts_dev.jsonl`), with no GPU.
- **Whole-photo diagnostics, dev (2026-12-20)**: `scripts/page_diagnostics.py` on the five files of
  the control run, output in `results/phase_b/dev_page_diagnostics.json` (345 of the 350 dev frames
  have scoreable fields, 337 of them found; all numbers below are on found frames). Exploratory:
  the splits were chosen after seeing the dev results and describe this data, they are not tests.
  - **Chance floor, corrected** (found frames; `raw` / `card_raw` / `card_prep`): docTR crnn 0.531 /
    0.558 / 0.536, parseq 0.534 / 0.552 / 0.534; EasyOCR 0.577 / 0.576 / 0.589; Tesseract 0.867 /
    0.640 / 0.592. CER on found frames: crnn 0.173 / 0.210 / 0.203, parseq 0.168 / 0.204 / 0.195.
    - Finding and straightening alone (`card_raw - raw`): CER gap 0.037 (crnn), 0.036 (parseq); floor
      gap 0.027 and 0.018, i.e. about three quarters and half of it is luck from extra text.
    - End to end (`card_prep - raw`): CER gap 0.030 and 0.027; floor gap 0.005 and 0.001 (18% and
      3%). The verdict "the pipeline does not help docTR on the whole photo" stands.
    - Cleaning alone (`card_prep - card_raw`): CER -0.007 / -0.009 but floor -0.022 / -0.018, so the
      small "cleaning helps docTR" verdicts of the whole-card comparison are within what extra
      printed text alone would give; they are not evidence that cleaning helps docTR.
  - **Where the end-to-end penalty sits (docTR, EasyOCR).** It is broad: the pipeline is worse than
    the raw photo on 28 of 35 document types for crnn and 25 of 35 for parseq, more on text fields
    (+0.034 / +0.033) than on numeric fields (+0.019 / +0.012). By capture condition it is
    concentrated in `partial`: docTR parseq +0.083, crnn +0.086, EasyOCR +0.053, against +0.009 to
    +0.028 (docTR) and -0.003 to +0.014 (EasyOCR) in clutter, hand, keyboard and table. Leaving
    `partial` out, the effect is still positive for docTR (parseq +0.016 [0.006, 0.026], crnn
    +0.019 [0.009, 0.029]) and not distinguishable from zero for EasyOCR (+0.004 [-0.007, 0.015]).
    By device: Galaxy S3 +0.039 (parseq) / +0.047 (crnn) against iPhone 5 +0.016 / +0.014.
  - **Tesseract**: helps on every one of the 35 document types and under every condition
    (-0.25 to -0.41), also without `partial` (-0.371 [-0.411, -0.330]).
  - Possible reasons given here at first (empty canvas in `partial` cards, resampling of the
    Galaxy S3 frames) were guesses; the audit entry below measures the main one: mislocated cards.
    Nothing in the pipeline is changed on the strength of these splits (rule 2).
- **Audit before the VLM step (2026-12-20).**
  - Files: every Phase B file is byte-identical in the project folder and the working copy; the
    project folder has nothing changed after the last push (b221c2ee) except the files committed
    since. GitHub is at b221c2ee, so the null-control fix, `scripts/page_diagnostics.py`, its tests
    and the last three results files are not pushed yet. Two stray copies were pushed by mistake:
    `Claude outputs/phase_b_paddle_only.ipynb` and `notebooks/phase_b_whole_photo-1.ipynb`
    (`Claude outputs/` is now in `.gitignore`).
  - Tests: the CI command (`uv sync --locked`, `uv run pytest -q`) on the tree as it will be after the
    next push: 73 passed (71 before the two tests added in this audit). No lint finding in a Phase B
    file; the one possible bug flagged in older code (B023, `scripts/stage8_final_test.py:127`) is a
    false positive (the closure is called in the same loop pass), so the Stage 8 numbers stand.
  - Numbers: the whole-photo summary recomputed independently from the five per-field CSVs matches
    `dev_page_run1_compact.json` exactly (12 settings, 12 effects, 0 mismatches; 3398 fields per
    setting, the same fields in every setting, every unlocated card row at 1.0). The 43 derived
    claims of the whole-photo entries were recomputed from their results files: all agree (four
    differ only by rounding an exact half up). Crop-benchmark and Rule 4 numbers match their files.
  - Fixed: decision rules 5 and 6 were listed out of order (content unchanged); the whole-photo
    rules now say when they were written; the whole-photo test cell did **not** compute the rule-11
    chance control although rule 11 says the test pass carries it. It now does (with its own page
    texts, `page_texts_test.jsonl`), checked end to end on the five sample frames.
  - **New finding: "found" is not "found correctly".** Promised by the `19_esp_drvlic` note and
    not done until now: dev frames checked for the symptom. With the pack's located and annotated
    corners (`scripts/page_diagnostics.py --frames`, section `localization` of
    `results/phase_b/dev_page_diagnostics.json`; exploratory, chosen after seeing the dev
    results): 31 of 337 found dev frames are mislocated (largest corner error above 10% of the card
    diagonal), 24 of them `partial`, 4 `hand`, 3 `clutter`. This is the localization weakness
    already measured in Stage 3 (`best` within 10 px on 30% of `partial` frames). End-to-end effect
    `card_prep - raw`:
    - mislocated frames: docTR parseq +0.185 [0.103, 0.273], crnn +0.183, EasyOCR +0.130,
      Tesseract -0.137 (the pipeline still helps Tesseract, which reads almost nothing on the raw photo);
    - well-located frames (306): docTR parseq +0.013 [0.006, 0.022], crnn +0.017 [0.009, 0.026],
      both still "hurts"; EasyOCR +0.002 [-0.007, 0.011], not distinguishable from zero; Tesseract
      -0.368 [-0.408, -0.329].
    So about half of docTR's end-to-end penalty comes from 31 mislocated cards (9% of found
    frames), which a raw-photo engine never suffers; the rest is small and its cause is not known
    (on well-located `partial` frames parseq +0.027 [-0.004, 0.067], not distinguishable from zero).
  - Consequence for the write-up: the pipeline reports a card as found when it is not, and nothing
    downstream knows. A localization confidence that routes doubtful frames to the raw-photo reader
    (Phase E, trust layer) is the natural next step; it is designed on dev and frozen before the
    test run, or reported as post-hoc.
- **Qwen2.5-VL-3B notebook built (2026-12-20), not yet run.** Rules 12-16 were written into
  `docs/PHASE_B.md` first ("Vision-language model": inputs and visual-token budget, the three fixed
  prompts, prompt choice on every 5th dev frame by `bench.choose_prompt`, greedy generation with
  a 384-token cap recorded per image, fp16-then-fp32 as engineering only, batch-1 latency
  definition, one guarded test run). Code: `src/docprep/vlm.py` (model, batching, OOM splitting,
  rendered-card self-test) and `notebooks/phase_b_qwen_vl.ipynb`, which writes
  `fields_dev_page_qwen25vl3b.csv` and `page_texts_dev_vlm.jsonl` in the format
  `scripts/page_diagnostics.py` already reads.
  - What was checked here and what was not: the cloud workspace cannot download the real weights
    (Hugging Face is blocked) and has no GPU. The batching, left padding, stop-token and truncation
    bookkeeping, the pixel cap (828 visual tokens for a 1010x640 card, 1232 for a large photo, under
    the 1280 limit), batch-invariance of the output (same text for an image alone or inside a batch)
    and the whole notebook flow including the guarded test cell were run on a **tiny random
    Qwen2.5-VL** built locally with transformers 4.57.1 (outputs are noise, so no accuracy number
    comes from it). Whether fp16 works on a T4 and what the real model reads are first known after
    the Kaggle run; the self-test and the fp32 fallback exist for exactly that.
  - Tests: `tests/test_vlm.py` (5 tests: prompts fixed, OOM split keeps order, single image that does
    not fit raises, self-test pass/fail, rendered image) and three new `bench` tests; 69 pass here
    without the two network-dependent files.
- **Qwen2.5-VL-3B first dev run (2026-12-20): invalid, fp16 overflow.** Kaggle T4, transformers
  4.57.1, fp16 passed the self-test (828 visual tokens) and ran 1034 images in about 2 h. The
  fields CSV recomputes exactly from the summary (3398 fields per setting) but the texts show
  the failure: 104 of 350 raw outputs, 13 of 342 `card_raw` and 5 of 342 `card_prep` outputs are 384
  times "!" (whole raw 29%, mostly the large 1920 px photos with ~1220 visual tokens). The headline
  (`raw` 0.441, `card_raw` 0.177, `card_prep` 0.152, pipeline "helps" -0.289) is therefore partly a
  measurement of the overflow and is **not quoted anywhere**; the file is kept as
  `results/phase_b/dev_vlm_run1_fp16_INVALID.json`. What was learned: the self-test must include
  large inputs; the prompt choice (P1) came from corrupted outputs and is void; the other 4
  `empty_text` and a few short outputs are not "!" runs and are left for the rerun to show.
  - Fix before the rerun (rule 15 amendment in `docs/PHASE_B.md`): precision ladder fp16 ->
    fp16 with float32 vision tower -> fp32, each accepted only after the self-test and a canary on
    the overflowed frames (`vlm.canary`), a degenerate output during the run rejecting that
    precision and restarting in the next one within the same run (a stop would have looped: Run All
    restarts at fp16, whose canary passes), prompt choice repeated from scratch, a new cache file so
    run 1's outputs are never reused, and the test run tied to the dev precision (`FORCE_DTYPE`).
    Overflowed raw frames are spread over 39 of 44 run-1 batches, so the overflow is per image and a
    canary of those frames is meaningful. Tests 71 pass; the tiny-model notebook flow passes with the
    canary stubbed (a random model's noise looks degenerate, which also shows the ladder rejecting it).
  - Not yet known: which rung will pass on a real T4. fp32 would roughly double the run time.
- **Qwen2.5-VL-3B dev run 2 (2026-12-20): valid.** Kaggle T4x2, repo commit 686de9fe,
  `results/phase_b/dev_vlm_run2_compact.json` (summary recomputed from the fields CSV: 0 mismatches,
  3398 fields per setting).
  - Precision (rule 15): plain fp16 passed the self-test but gave degenerate output on **24 of 24**
    canary images, so the overflow reproduces image by image; fp16 with a float32 vision tower
    (`float16_vf32`) passed the self-test and 0 of 24 and was used. No degenerate output in the
    whole run (1034 images; 51 cut at 384 tokens, 4 empty). So the overflow was in the vision
    tower, not the language model.
  - Prompt (rule 13, 70 frames, this precision): P1 0.0945, P3 0.0960, P2 0.0989, so **P1**, the same
    prompt the void run picked.
  - Dev, 350 frames, page CER: `raw` 0.153 [0.131, 0.176], `card_raw` 0.149, `card_prep` 0.147
    [0.122, 0.172]. Every pipeline effect is **not distinguishable from zero**: end to end
    `card_prep - raw` -0.006 [-0.022, 0.009]; on the 280 frames not used for prompt choice +0.001
    [-0.018, 0.019]; on found frames -0.012 [-0.027, 0.003]. Chance floors are alike for the three
    inputs (0.544 / 0.550 / 0.558, median 194-214 characters), so luck does not move this comparison.
  - Against the best whole-photo engine, paired on the same fields (offline): Qwen on the raw
    photo is better than docTR parseq on the raw photo by -0.028 [-0.043, -0.012], and Qwen on the
    pipeline's card by -0.034 [-0.047, -0.022]. It is the most accurate whole-image reader on dev.
    The price is speed: batch-1 median 9.0 s per raw photo and 7.3 s per card on one T4 (about 100
    generated tokens, p95 about 21-23 s), against 0.42 s / 0.38 s for docTR parseq; peak 8.8 GB on GPU 0.
  - Localization split (exploratory, `results/phase_b/dev_vlm_diagnostics.json`), same 31
    mislocated frames as before: on the 306 well-located frames the pipeline **helps** Qwen,
    `card_prep - raw` -0.026 [-0.041, -0.014]; on the 31 mislocated frames it hurts, +0.164
    [0.092, 0.239]. The two cancel in the average. That is the same structure as for docTR, now with a
    real gain underneath, which makes the Phase E localization confidence (send doubtful frames
    to the raw photo) the obvious next step. It is designed on dev and frozen before the test run,
    or reported as post-hoc.
  - Texts: 2 raw outputs are long invented lists of Russian place names (`HS08_15`, `PS22_15`), a
    hallucination rather than an overflow; a few short outputs are correct non-Latin text.
  - Settings to freeze for the single test pass: `PROMPT_ID_FROZEN = "P1"`, `FORCE_DTYPE = "float16_vf32"`.
- **Localization confidence, step 1 (2026-12-21): signals script.** Plan B agreed: before the
  single test pass, design on dev a rule that sends doubtful card locations to the raw-photo
  reader, freeze it, then run the test once with it. The pipeline's own confidence
  (`Located.score`, masked template correlation) was not stored by the packing script, so
  `scripts/loc_signals.py` re-runs the frozen localization on the 350 dev photos (dev only by
  construction) and records the run-time signals: chosen score and source, both candidates'
  scores, keypoint inliers, the margin and corner agreement between the two candidates, and quad
  geometry (area, aspect error against the template, smallest angle, corners outside the photo).
  `corner_error` (against the annotated corners) is recorded as the target only.
  - Found while testing: keypoint RANSAC is not seeded, so repeated localization of one photo
    differs by about 0.1 px and 0.0004 in score (sample frame, 4 calls). Too small to change any
    result; the frozen pipeline is left as it is and the script compares with the pack at a 2 px
    tolerance, reporting the median and largest difference. Tests: `tests/test_loc_signals.py`
    (2 tests; same choice as `locate_document` on the sample frame, geometry signals).
  - First PC run (2026-12-21, 15 workers): 342 / 350 located, as packed. 322 / 350 matched the
    pack at 2 px; of the other 28, 24 are keypoint jitter of 2-7 px on frames with few inliers,
    and 4 change the chosen position: `PS20_15` and `PA35_15` (packed `edge`, corner error 0.25 and
    0.27) come out right on the rerun (0.04), `HA48_15` gets worse (0.04 -> 0.10), `HS20_15` moves
    22 px. So the pack, and every benchmark reading made from it, is one draw of a slightly random
    localization; seeding it is a Phase F item and the frozen pipeline is not changed now.
    Consequence: the confidence rule must judge the **packed** position (the readings and the test
    cards come from it). The script now also scores the packed quad (`pack_score`, `pack_` geometry,
    `pack_corner_error`), all deterministic, and the jitter tolerance is 10 px.
  - Exploratory first look on the rerun positions (35 of 342 above 0.10 corner error): AUC of
    `aspect_err` 0.967, `score` 0.920, `kp_inliers` 0.908, `agree` 0.906, `min_angle` 0.848,
    `margin` 0.835; `outside_frac` 0.622, `area_frac` 0.611. To be redone on the `pack_` signals.
- **Localization confidence, steps 2-3 (2026-12-21): rule chosen and applied on dev.** Second PC run
  of `scripts/loc_signals.py`: 345 / 350 match the pack at the 10 px tolerance, 342 packed positions
  scored, 36 mislocated. Rules 17-20 were written into `docs/PHASE_B.md` before any rule was applied
  to a reading. By rule 18 (localization alone, Youden's J): **read the raw photo when no card was
  found or `pack_aspect_err > 0.11565`**. It routes 32 / 36 mislocated and 3 / 306 well-located
  frames; 307 of 350 dev frames keep the card. `results/phase_b/dev_route_rule.json`.
  - Effect on dev (existing readings, rule 1 verdicts, page CER; routed vs raw, routed vs card_prep):
    - Qwen2.5-VL-3B: routed **0.131** vs raw 0.153 (-0.022 [-0.035, -0.011], helps) and vs card_prep
      0.147 (-0.016, helps). The pipeline goes from "no difference" to a clear gain.
    - docTR parseq: 0.196 vs raw 0.181 (+0.015 [0.007, 0.024], still hurts) and vs card_prep 0.210
      (-0.014, helps); crnn the same pattern (+0.018 vs raw, -0.014 vs card_prep).
    - EasyOCR: 0.355 vs raw 0.352 (not distinguishable) and vs card_prep 0.365 (-0.010, helps).
    - Tesseract: 0.345 vs card_prep 0.339 (+0.007 [0.001, 0.013], hurts) and vs raw 0.681 (-0.336):
      for an engine that cannot read the raw photo, falling back to it costs a little.
  - Reading: the rule removes most of the damage mislocated cards did, for every engine. What is
    left for docTR is the small penalty on well-located cards measured before (+0.013); for
    Qwen the rule turns the pipeline into a measurable gain. The rule was chosen after seeing the
    dev localization split, so the dev numbers are optimistic; the test pass is the check.
- **Check before the test pass (2026-12-21).** GitHub (`07b949a`) matches the workspace except
  `results/phase_b/loc_signals_dev.jsonl` (Windows line endings only, content identical) and the
  untracked scratch notebook `phase_b_paddle_only.ipynb`. Found: `tests/test_loc_signals.py` passed
  here only because this workspace has a template image the repo does not, so **CI failed on
  `07b949a`**. Fixed: the test skips when the committed sample has no template, and
  `scripts/loc_signals.py --root` now also locates the template (it used the default folder;
  results unchanged on the PC, where both are the same). GitHub tree plus fix: 87 passed, 1 skipped.
  The routed dev numbers were recomputed with independent pandas code (no `docprep.route`): all
  five engines identical, 307 frames kept, 32 / 36 mislocated and 3 / 306 well-located routed. All
  three test cells are guarded (`FROZEN_CONFIRMED = False`) and run once (`TEST_RUN_DONE`), but each
  needs variables from its dev cells, so a test session reruns dev first (Qwen: about 2 h extra).
- **Prepared the single test pass (2026-12-21), nothing run on test yet.**
  - `TEST_ONLY` switch in all three notebooks (generator output post-processed by
    `/tmp/nb/add_test_only.py`, cloud helper): the dev cells are skipped and the test cell builds
    its effect list (and for Qwen its model record) with the dev formulas. Checked on the sample
    pack with Tesseract (crop and whole photo) and the tiny stand-in Qwen: test summaries identical
    to the old dev-then-test flow, dev mode unchanged. Saves about 3 GPU hours.
  - `scripts/loc_signals.py --set test|midv2019 --frozen-rule-confirmed`: refuses without the flag
    and refuses to overwrite an existing file (computed once). MIDV-2019 frames are read from their
    own folder with MIDV-500 templates (`--tpl-root`), as when packing.
  - `scripts/route_report.py`: applies the frozen rule to existing readings; on dev it reproduces
    `dev_route_rule.json` exactly, so the test analysis is fixed before the test.
  - `docs/PHASE_B.md`, section "Frozen for the single test pass": every setting, and the procedure.
  - Tests: 76 passed, 1 skipped here (the localization test needs a template the repo sample lacks;
    run against a complete sample it passes, 3 / 3).
- **Single test pass done (2026-12-21).** Signals on the PC (`loc_signals_test.jsonl`: 420 frames,
  413 located, all scored; `loc_signals_midv2019.jsonl`: 168 / 165), then the three notebooks once
  on Kaggle in `TEST_ONLY` mode at repo commit `03935147` (crop, whole photo, Qwen with
  `float16_vf32` + `P1`; the frozen precision passed its canary with 0 / 24 degenerate, and none of
  the 1744 Qwen test generations is degenerate). Checks: every summary recomputed from its fields
  CSV with 0 mismatches; every setting has 3858 test and 1644 MIDV-2019 fields; Qwen images
  1246 / 498 as expected. Routed numbers by the pre-written `scripts/route_report.py`.
  Results and verdicts: `docs/PHASE_B.md`, section "Test results". In short: Tesseract needs the
  pipeline; docTR, EasyOCR and PaddleOCR are hurt by it; Qwen is neutral to it, and with the
  localization-confidence rule the pipeline gives Qwen a measurable gain (routed 0.097 vs raw 0.118,
  -0.021 [-0.041, -0.006]), the lowest error of all. Of the dev verdicts, two did not repeat
  (docTR parseq crop "helps" -> no difference; Tesseract routed vs card "hurts" -> no difference).
  The rule does not transfer to steep camera angles (MIDV-2019 `distorted`), found post-hoc.
  `19_esp_drvlic` diagnosed post-hoc: Tesseract page segmentation on that layout, not localization.
  - Next: Phase E (trust layer: MRZ check digits, validators, and a perspective-aware localization
    confidence, to be checked on fresh data, not this test set), then C, D, F, G.
- **Check after the test pass (2026-12-22).** GitHub `774f447` matches the workspace; 88 passed,
  1 skipped on a fresh clone. **Correction:** the write-up blamed the confidence rule's MIDV-2019
  failure on bent cards. That was an unchecked guess and is wrong: the `distorted` clips are flat
  cards under strong perspective, and the annotated corners show it (opposite-side length ratio
  median 1.23 against 1.06 on test). No number or verdict changes, only the explanation.
- **README covers Phase B (2026-12-22).** New section "Does it help modern OCR too?" with the
  test table, the fallback and where it fails; the reuse of the 14 test types is stated there and in
  `docs/PHASE_B.md`, which no longer calls them "unseen".
- **Phase E part 1 (2026-12-22): perspective-aware card-position check, designed, not yet confirmed.**
  Rules in `docs/PHASE_E.md`, written first. `route.view_error` asks whether four corners can be a
  flat card of the template's proportions seen by a phone camera. First threshold (Youden on dev,
  0.02495) still doubted 23 of 74 good steep cards on the seen MIDV-2019 photos, so rule 2 was
  revised in writing to a threshold from simulated steep cards with dev locating errors: 0.0556.
  Descriptive: good steep cards doubted 40 -> 1 of 74; MIDV-2019 Tesseract with fallback
  0.482 -> 0.390, Qwen 0.130 -> 0.114. Phase B's reported numbers are unchanged (old rule).
  Next: `scripts/confirm_view_rule.py` on MIDV-2019 photos of the 35 dev types (~4.6 GB, never
  downloaded before). Tests: 79 passed, 1 skipped.
