# Robust Document OCR Preprocessing

[![tests](https://github.com/MahmoudOsama20/Robust-Document-OCR-Preprocessing/actions/workflows/tests.yml/badge.svg)](https://github.com/MahmoudOsama20/Robust-Document-OCR-Preprocessing/actions/workflows/tests.yml)
[![demo](https://img.shields.io/badge/live%20demo-Railway-8a2be2)](https://docprep-demo-production.up.railway.app)
[![license: MIT](https://img.shields.io/badge/license-MIT-blue)](LICENSE)
![python 3.12](https://img.shields.io/badge/python-3.12-3776ab)

**Halves Tesseract's field error on phone photos of ID cards, on document types the pipeline was
never tuned on: CER 0.636 → 0.329 on the held-out MIDV-500 split.**
[Try the live demo](https://docprep-demo-production.up.railway.app) (free instance: may take a few seconds to wake) · [why no external thresholding](docs/threshold_decision.md) ·
[does it help modern OCR?](#does-it-help-modern-ocr-too) · [lab notebook](docs/PROGRESS.md)

**Then tested on five modern readers, where the pipeline alone does not help.** docTR and
EasyOCR read the untouched photo better. Qwen2.5-VL gains only when the pipeline also checks
whether it found the card correctly and falls back to the original photo when in doubt:
error 0.118 → 0.097.

![A held-out photo: card found, straightened, lighting evened out, fields read](docs/demo.png)

Phone photos of ID cards are often taken at an angle, in dim light or with shadows, and
Tesseract reads them badly. This project builds a preprocessing pipeline that cleans such a
photo before OCR and measures, field by field, how much it helps. The dataset is MIDV-500,
with MIDV-2019 for real low light and strong distortion.

**Result on 14 document types never used for tuning** (MIDV-500, 3,858 fields):

| | Mean field CER [95% CI] | Fields read exactly |
| :-- | :-- | :-- |
| Before: Tesseract on the raw photo | 0.636 [0.587, 0.686] | 17.4% |
| Card straightened with the *annotated* corners, no other processing | 0.366 [0.327, 0.403] | 38.3% |
| **After: this pipeline** (fully automatic) | **0.329 [0.294, 0.371]** | **41.1%** |

The pipeline roughly halves the reading error: -0.306 [-0.353, -0.259]. It also reads 23.7
points more fields exactly, and it beats a perfectly straightened but otherwise
unprocessed card (-0.036 [-0.059, -0.010]).
On MIDV-2019 the error falls from 0.721 to 0.452 (-0.269 [-0.338, -0.202]).
CER = edit distance / true length per field, capped at 1. CIs are cluster bootstraps
over video clips. Every number in this README comes from a file under [`results/`](results/).

![Field reading errors before and after preprocessing, held-out test](results/figures/stage9_results.png)

## The pipeline

```mermaid
flowchart LR
    A["Phone photo"] --> B["Locate card<br/>SIFT keypoints on the template's<br/>static design, or refined edge lines"]
    B --> C["Straighten<br/>homography to ISO size at 300 DPI<br/>(orientation from the template)"]
    C --> Q{"Sharpness < 70.5?"}
    Q -- yes --> R["Suggest a retake"]
    Q -- no --> D{"Noise sigma > 1.762?"}
    D -- yes --> E["Bilateral filter"]
    D -- no --> F
    E --> F["Background division<br/>per colour channel, 31 px"]
    F --> G["Field crops"]
    G --> H["Tesseract --psm 13<br/>colour crop and Leptonica adaptive Otsu;<br/>keep the more confident reading"]
```

| Step | What it does | Decided in |
| :-- | :-- | :-- |
| Locate + straighten | Matches the card to its template using only the static design; personal regions are masked. Falls back to straight-edge fitting, then warps to 300 DPI | Stage 3 |
| Blur check | Variance of the Laplacian on the straightened card; below 70.5 the photo is flagged for a retake | Stage 3 |
| Noise-gated denoising | Bilateral filter, only when the estimated noise (Immerkaer, 1996) exceeds 1.762 | Stage 6b |
| Illumination | Background estimate by grey-level closing, divided out on each colour channel | Stage 4 |
| Binarization | **No external thresholding**; Tesseract thresholds the normalised image itself (see below) | Stages 5-6 |
| Reading | `--psm 13` on the colour crop and on the grey crop with Leptonica adaptive Otsu, keeping the higher-confidence reading | Stage 7 |

### Why this thresholding method

The brief asked for adaptive thresholding and why it was chosen. Ten methods were compared
by how well Tesseract then reads the fields:
- **Classical, tuned on dev:** global Otsu, adaptive mean, adaptive Gaussian, Niblack,
  Sauvola, Wolf-Jolion, Bradley-Roth.
- **Built into Tesseract 5:** Otsu, Leptonica adaptive Otsu, Sauvola.

The rule was written down before the runs: a method had to be no worse than skipping
external thresholding on real photos *and* under synthetic dim light and shadows. No method
met it. Adaptive Gaussian was best on real photos but collapsed in dim light, turning noise
into specks. Leptonica adaptive Otsu was the most robust but just missed the shadow
condition.

So the adaptive work is done by **background division**, which flattens shadows and
vignetting, and Tesseract binarizes the normalised image itself. Full reasoning, figures and
the decision log: [`docs/threshold_decision.md`](docs/threshold_decision.md).

![Paired CER difference of every thresholding method vs no external binarization](results/figures/stage5_threshold_heatmap.png)

## What each step contributes (held-out test)

Each row changes one part of the final pipeline (`results/stage8_summary_test_rescored.json`,
paired CER difference, variant minus final; positive = the step helps):

| Changed part | MIDV-500 test | Synthetic shadow | Synthetic dim + shadow | MIDV-2019 low light |
| :-- | :-- | :-- | :-- | :-- |
| Stage 1 corners instead of Stage 3 geometry | +0.400 [+0.362, +0.437] | n/a | n/a | +0.161 [+0.120, +0.199] |
| No background division | +0.011 [+0.006, +0.015] | +0.075 [+0.061, +0.088] | +0.068 [+0.056, +0.081] | +0.022 [+0.012, +0.035] |
| No noise gate (never denoise) | +0.000 | +0.000 | +0.137 [+0.114, +0.161] | +0.000 |
| Stage 6 reading (`--psm 7`, colour only) | +0.010 [+0.003, +0.017] | +0.006 [-0.004, +0.015] | +0.112 [+0.093, +0.131] | +0.049 [+0.022, +0.081] |
| Annotated corners instead of located ones | +0.007 [-0.019, +0.029] | n/a | n/a | n/a |

Geometry matters most. Background division and the reading configuration help everywhere,
and most under shadow and low light. On real photos, located corners are as good as
annotated ones.

## Before and after on test photos

![Raw photo, processed card and readings for two test photos](results/figures/stage9_before_after.png)

The top row is a hand-held MIDV-500 test photo; names and dates read correctly after
processing. The bottom row is a real low-light MIDV-2019 photo: the card is recovered
geometrically, but the text stays grainy and many fields are still misread. That is the
main open problem (see Limitations).

## Does it help modern OCR too?

The same frozen pipeline was tested with stronger readers: two docTR models, EasyOCR and the
vision-language model Qwen2.5-VL-3B. Each reads a whole image, with no field boxes. Mean field
error on the 14 test types (420 photos, 3,858 fields; lower is better):

| Reader | Raw photo | Pipeline card | Card, or raw photo when in doubt | Pipeline card vs raw photo [95% CI] |
| :-- | :-- | :-- | :-- | :-- |
| Qwen2.5-VL-3B | 0.118 | 0.108 | **0.097** | -0.010 [-0.032, +0.009], no clear effect |
| docTR (PARSeq) | **0.139** | 0.178 | 0.158 | +0.040 [+0.023, +0.057], hurts |
| docTR (CRNN) | **0.143** | 0.185 | 0.163 | +0.042 [+0.025, +0.060], hurts |
| EasyOCR | **0.295** | 0.311 | **0.295** | +0.016 [+0.002, +0.033], hurts |
| Tesseract | 0.643 | **0.302** | 0.305 | -0.341 [-0.390, -0.292], helps |

A field counts by its best-matching piece of the page text, so these numbers are not comparable
with the field-crop numbers above. PaddleOCR was tested on field crops only, where cleaning
hurt it slightly (+0.008 [+0.005, +0.011]).

**Knowing when the card was found wrongly.** On dev, about half of docTR's loss came from the
one card in ten that was located in the wrong place. The fallback compares the found card's
shape with its template and reads the raw photo when they disagree or no card was found. It was
chosen on dev from card positions alone, without looking at any OCR result, then frozen. On test:
- It caught 32 of 45 wrongly located cards and doubted 4 of 368 good ones.
- Qwen improved by 0.021 over the raw photo [0.006, 0.041], to the lowest error of all readers.
- docTR recovered about half its loss, but is still better off with the raw photo.

**Where the fallback fails.** On MIDV-2019 photos taken at a steep angle it doubted 40 of 74
correctly located cards, because it ignores perspective. For Tesseract on MIDV-2019 that cost
+0.099 [+0.050, +0.157] against always using the card. Qwen gained nothing there.

**Cost.** Qwen is the most accurate and by far the slowest: about 9 s per photo on a T4 GPU,
against about 0.4 s for docTR (medians, one image at a time, on dev).

Rules, dev results and every verdict: [`docs/PHASE_B.md`](docs/PHASE_B.md). Numbers:
[`results/phase_b/`](results/phase_b/).

## How it was evaluated

- **Data.** 50 MIDV-500 document types; 3 frames per video clip (frames 05, 15, 25),
  1,550 frames in all. Field boxes and values come from the MIDV-500 template annotations.
  Downloaded without the full ~45 GB of zips, by reading only the needed files from each
  remote zip (`scripts/stage2_download.py`).
- **Split by document type** (`configs/splits.json`): 35 dev types for every decision and
  14 test types run once at the end of the Tesseract study (Stage 8). The modern readers and
  the fallback were later run once on the same 14 types, so that second test is not on
  completely fresh data. `09_chn_id` is excluded (no Latin-script
  fields).
- **Metric.** Field CER on Latin-script fields fully inside the photo, upper-cased with
  diacritics removed. This is goal-directed evaluation (Trier & Jain, 1995): a preprocessing
  step is better only if Tesseract reads more correctly.
- **Statistics.** Paired differences with 95% CIs from a cluster bootstrap over clips,
  because frames of one clip are correlated.
- **Pre-declared rules.** Every adoption rule was written before the run that applied it,
  and changes are logged with their reasons in [`docs/PROGRESS.md`](docs/PROGRESS.md).
- **Stress set.** Synthetic dim light, a cast shadow, and both, applied after
  straightening (`src/docprep/stress.py`), because real MIDV-500 photos contain few hard
  shadows.

Dev journey (mean field CER on dev; see `docs/PROGRESS.md` for frame sets and CIs):
- Raw photo: 0.698.
- Card straightened with Stage 1 corners: 0.753.
- With annotated corners: 0.408.
- With Stage 3 geometry: 0.383.
- Plus background division: 0.365.
- Plus the Stage 7 reading: 0.355 (on frames 15 + 25).

## Quick start

Requirements: Windows, macOS or Linux; [uv](https://docs.astral.sh/uv/); Tesseract 5 with
`eng` data (the Windows build installs to `C:\Program Files\Tesseract-OCR`, which is found
automatically).

```bash
uv sync
uv run pytest -q                                   # unit tests
uv run python scripts/stage2_download.py           # MIDV-500 subsample, ~4.3 GB (templates + frames)
uv run docprep doctypes                            # list document templates
uv run docprep read photo.jpg --doctype 43_tur_id --out out/
uv run docprep read photo.jpg --doctype auto       # try all 50 templates
```

`docprep read` prints every Latin-script field with its confidence. With `--out` it also
writes `rectified.png` (the straightened card), `prepared.png` (what Tesseract reads) and
`fields.json`. It warns when the photo looks too blurred.

The web demo runs the same code:

```bash
uv run --with gradio python space/app.py          # local, http://127.0.0.1:7860
uv run python scripts/build_space.py              # deployable bundle -> dist/space/
```

`dist/space/` is the [docprep-demo](https://github.com/MahmoudOsama20/docprep-demo) repository:
a Dockerfile with Tesseract that Railway's free plan builds and serves. The free instance has
little memory, so the hosted demo shrinks photos to 1920 px (the MIDV-500 frame size) and
offers no `auto` document type.

### Reproducing every stage

| Stage | Command | Output |
| :-- | :-- | :-- |
| 2 Data, split, baselines | `scripts/stage2_download.py`, `scripts/stage2_make_splits.py`, `scripts/stage2_baseline.py` | `results/stage2_*` |
| 3 Geometry | `scripts/stage3_geometry.py` | `results/stage3_*` |
| 4 Illumination | `scripts/stage4_photometric.py --set real` and `--set stress` | `results/stage4_*`, `results/geometry_dev.json` |
| 5 Binarization | `scripts/stage5_binarize.py --phase all` | `results/stage5_*` |
| 6 Denoising | `scripts/stage6_denoise.py --phase all`, `scripts/stage6b_gated_denoise.py` | `results/stage6*` |
| 7 Reading | `scripts/stage7_fieldocr.py --phase all` | `results/stage7_*` |
| 8 Test (once) | `scripts/stage2_download.py --dataset midv2019 --types <test types>`, `scripts/stage8_final_test.py --final-test-run`, `scripts/stage8_rescore.py` | `results/stage8_*` |
| Phase B, modern readers | `scripts/pack_for_kaggle.py`, then `notebooks/phase_b_*.ipynb` on Kaggle (GPU T4 x2) | `results/phase_b/` |
| Phase B, fallback | `scripts/loc_signals.py`, `scripts/route_report.py` | `results/phase_b/loc_signals_*`, `route_*` |
| Figures | `scripts/make_stage5_figures.py`, `scripts/make_stage9_figures.py`, `scripts/make_demo_figure.py` | `results/figures/`, `docs/demo.png` |

Run each with `uv run python ...`. Every script prints its own runtime, and each stage's
entry in `docs/PROGRESS.md` records the machine and Tesseract version.

## Repository layout

```
src/docprep/     pipeline code: midv (data), localize + geometry + rectify (Stage 1/3),
                 photometric (4), binarize (5), denoise (6), fieldocr (7), pipeline (frozen),
                 evaluation + stats (CIs), stress, cli; bench, vlm, route (Phase B)
scripts/         one script per stage, plus figure scripts
notebooks/       Kaggle GPU notebooks for the modern readers (Phase B)
tests/           unit tests (uv run pytest -q), run by GitHub Actions on every push
space/           Gradio demo (app.py) with its Dockerfile
configs/         splits.json (frozen dev/test split)
results/         every number and figure quoted in the docs
docs/            PLAN.md, PROGRESS.md (full lab notebook), threshold_decision.md, PHASE_B.md
data/raw/        downloaded data (not in git, except one MIT-licensed sample frame)
```

## Limitations

- **Real low light is still hard.** On MIDV-2019 low light the pipeline gets 0.614, against
  0.806 on the raw photo and 0.689 with annotated corners alone. The remaining error comes
  from low contrast and blur, which no step targets.
- **The noise gate never fired on real photos.** Real low-light cards measured at most 1.24
  against the 1.762 threshold; phones denoise in camera. Its benefit is shown only on
  synthetic noise.
- **Known document type.** Localization needs the document type and a template image.
  `--doctype auto` tries every template. In MIDV-500 the template is the printed specimen
  itself; personal regions are masked so only the static design is used.
- **The wrong-card check ignores perspective**, so it doubts good cards shot at a steep angle
  (see above). It is a research result: `docprep read` and the demo do not use it yet.
- **Latin script and `eng` only.** The 43 non-Latin template fields and placeholder fields (`*`, `-`)
  are not scored.
- **Six of seven classical thresholding methods ended tuning on a grid edge**, so they may
  not have been at their best.
- **Speed.** About 6.9 s per frame in the Stage 8 run, with 15 frames processed in parallel;
  the confidence ensemble reads each field twice (`results/stage8_summary_test.json`).

## References

- Arlazarov et al., MIDV-500, Computer Optics 43(5), 2019. Bulatov et al., MIDV-2019, ICMV 2019.
- Otsu, 1979; Niblack, 1986; Sauvola & Pietikäinen, 2000; Wolf & Jolion, 2004; Bradley & Roth,
  2007; Gatos, Pratikakis & Perantonis, 2006; Trier & Jain, 1995.
- Immerkær, Fast noise variance estimation, CVIU 64(2), 1996. Tomasi & Manduchi, Bilateral
  filtering, ICCV 1998. Lowe, SIFT, IJCV 2004. Skoryukina et al., document localization by
  feature points, ICMV 2017.
- Full list with the decision evidence: [`docs/threshold_decision.md`](docs/threshold_decision.md).

## License

Code: [MIT](LICENSE). The MIDV-500 and MIDV-2019 data are not redistributed here (except one
sample frame under its own license in `data/raw/midv500_sample/`); they are provided by
Smart Engines, whose documentation lists the terms and image attributions.
