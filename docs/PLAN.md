# Project Plan: Robust ID-Card OCR Preprocessing (A to Z)

Status on 2026-12-02: Stages 0-8 done (test run once on 2026-12-02); pipeline frozen (geometry -> gated bilateral -> background division -> Tesseract psm 13, colour/Leptonica confidence ensemble) (see docs/PROGRESS.md for all measured numbers).
No numbers in this file are results, except the short status notes in the roadmap table,
which are copied from docs/PROGRESS.md.

---

## 1. What we are really solving

Users upload phone photos of ID cards. Tesseract fails on them. The Stage 0 baseline shows
why on one real MIDV-500 frame (`results/stage0_baseline.json`): Tesseract reads only the
large title line; ID number, birth date and expiry all score CER 1.0. The card covers just 20%
of the frame (about 238 DPI), sits on clutter, and is in perspective.

So the problem has three layers, in order of how much they hurt:

1. **Geometry**: where the card is, perspective, rotation (0/90/180/270 and small skew), scale.
2. **Photometry**: dim light, cast shadows, glare, colored security backgrounds (guilloche).
3. **Noise**: sensor noise, JPEG artifacts, motion blur.

Most tutorials start at layer 3 (threshold + denoise). The evidence says to start at layer 1.

## 2. Lessons we already have (read before designing)

The current `README.md` describes an **earlier version** of this project. Its result files
(`results/FINAL_*.csv`, `results/gallery/`, `binarize.py`, `deskew.py`, `cli.py`) are no
longer in the repo, so under AGENTS.md rule 3 its numbers count as **UNVERIFIED** until they
are reproduced. Its findings still guide the design, as hypotheses to re-test:

- Adaptive Gaussian binarization **helped on synthetic stress** (shadows, darkening,
  rotation) but **hurt on real, well-lit, rectified crops** compared with feeding raw color
  to Tesseract.
- Global Otsu collapsed under synthetic shadows.
- One document type (German licence, pink guilloche) took most of the loss.
- Crops were cut using the ground-truth corners, so the hardest real step (finding the card)
  was never tested.

Why binarization can hurt: Tesseract 4/5 already binarizes internally for layout (Otsu by
default, and since v5 also Leptonica adaptive Otsu and Sauvola through `thresholding_method`),
and its LSTM recognizer was trained on rendered grayscale text lines. A hard external threshold
throws away anti-aliasing the recognizer can use and turns background texture into fake strokes.

**Design consequence:** binarization is a *tool we select by measurement, per condition*,
not a step we always run. The pipeline's main job is geometry plus illumination
normalization; thresholding is the last and most carefully tested decision.

## 3. Target pipeline (runtime)

```
photo
 └─ 1 Localize card ............. multi-cue contour search            [done, Stage 1]
 └─ 1b Quality gate .............. reject heavily blurred frames (variance of Laplacian) -> re-capture
 └─ 2 Refine corners ............ fit straight edges, ignore rounded corners; keypoint
                                  matching to the masked template; keep the better
 └─ 3 Rectify ................... homography to canonical card, ~300 DPI (ID-1: 1011 x 638 px)
 └─ 4 Orient + deskew ........... 0/90/180/270 via aspect + Tesseract OSD; residual skew
                                  via projection profile (Postl) / Hough on text lines
 └─ 5 Gray conversion ........... pick the channel mix that maximizes text/background
                                  contrast (black ink vs colored guilloche)
 └─ 6 Illumination normalize .... estimate background (morphological close / large median),
                                  divide it out ("flat-field"); optional CLAHE
 └─ 7 Denoise ................... median vs bilateral vs non-local means, chosen on dev
 └─ 8 Binarize (optional) ....... Otsu / adaptive mean / adaptive Gaussian / Niblack /
                                  Sauvola / Wolf-Jolion / Bradley-Roth / Tesseract-internal
 └─ 9 Cleanup ................... connected-component speck removal, size-aware
 └─ 10 Field OCR ................ crop fields via template boxes; per-field psm 7 and
                                  character whitelists (digits for IDs and dates)
 └─ 11 Select ................... per field, keep gray or binary output by Tesseract
                                  confidence (guards against the "binarization hurts" case)
```

Steps 1 to 4 handle geometry ("deskewing" in the brief, done properly as rectification),
steps 5 to 9 handle light and noise, and steps 10 and 11 shape the input to what Tesseract expects.

## 4. Data plan

| Set | Source | Purpose |
| :-- | :-- | :-- |
| **MIDV-500** | `midv500` package (fcakyon) / Smart Engines FTP | 50 doc types x 10 clips x 30 frames (1080x1920); conditions TS table, KS keyboard, HS hand, PS partial, CS clutter |
| **MIDV-2019** (recommended) | same toolkit | adds real **low-light (L)** and **strong-distortion (D)** clips: real evidence for "dimly lit", in place of synthetic darkening |
| **S2 synthetic stress** | generated from dev crops | controlled grid: rotation, gamma, shadow gradient, noise, blur, to plot degradation curves |

- **Subsample:** every 10th frame (3 per clip) to keep disk and runtime manageable: about 1,500
  MIDV-500 frames. Raise it later if confidence intervals are too wide.
- **Field ground truth:** MIDV-500 ships per-type template annotations (field boxes + values).
  Stage 2 verifies the format and replaces the hand-typed `configs/sample_fields.json`.
- **Splits** (`configs/splits.json`): by **document type**, dev about 70% / test about 30%,
  stratified by script and type (ID / passport / licence). Test is run once, at the end.
- **PS (partial)** frames: the card is partly out of frame, so they are reported separately and not
  mixed into the headline numbers.
- **Disk:** the Windows machine is low on free space (the local Linux workspace could not
  start because it needs ~17 GB). Download one doc type at a time and keep only the subsampled
  frames.

## 5. Evaluation protocol

- **Goal-directed evaluation** (Trier & Jain, 1995): no pixel-level ground truth exists for
  binarizing ID photos, so a method is "better" only if Tesseract reads more fields correctly.
- **Primary metric:** field-level CER (capped at 1.0) and field exact-match rate, as in the MIDV
  papers. **Secondary:** per-field-type accuracy (numeric, date, name, MRZ), Tesseract mean
  confidence, preprocessing latency.
- **Oracle split:** every experiment is run twice: with *detected* corners (end-to-end) and with
  *ground-truth* corners (oracle). Comparing the two separates localization errors from
  photometric errors.
- **Baselines:** raw frame; raw rectified color; rectified gray; Tesseract
  `thresholding_method` 0/1/2 on rectified gray. Any external binarizer has to beat the best of
  these.
- **Statistics:** paired bootstrap with 95% CIs clustered by clip (frames in a clip are not
  independent); report per doc type and per condition, not only the global mean.
- **Ablation:** remove one step at a time from the frozen pipeline.

## 6. Stage roadmap

Each stage ends with: tests pass (`uv run pytest -q`), a PROGRESS.md entry, and a git
commit `stage-N: <title>` (AGENTS.md rule 5).

| # | Stage | Output | Done when |
| :-- | :-- | :-- | :-- |
| 0 | Raw baseline | `stage0_baseline.json` | **done** |
| 1 | Card localization | `localize.py`, `stage1_localization.json` | **done** (1 frame, IoU 0.958) |
| 2 | Data + harness at scale | download/subsample script, template field GT loader, `splits.json`, batch runner, Stage 0/1 re-run on dev | **done** |
| 3 | Rectify, orient, deskew | `geometry.py`: edge-line corner refinement, SIFT keypoint localization on the masked template, template orientation, blur gate (ECC tested, dropped) | **done** (`s3_best` CER 0.383 vs 0.408 annotated corners) |
| 4 | Gray + illumination | `photometric.py` (channel choice, background division, CLAHE), `stress.py` (synthetic dim / shadow) | **done** (`color_div31` 0.365 vs 0.383; binarization input `lum_div31`) |
| 5 | **Binarization bake-off** | `binarize.py` with 7 external methods + 3 Tesseract-internal modes, tuned on frame 05, scored on frames 15/25 and stress | **done**; decided in Stage 6 |
| 6 | Denoise + cleanup + final thresholding decision | `denoise.py` (median, bilateral, NLM, speck removal, noise estimate); Stage 6b noise-gated bilateral | **done**: no external binarization (`docs/threshold_decision.md`); denoising = noise-gated bilateral (6b) |
| 7 | Field OCR + selection | `fieldocr.py`: whitelist, psm 13, scaling, border, confidence ensemble; screen then confirm | **done**: psm 13 + ensemble adopted (dev real 0.369 -> 0.355; dim + shadow 0.644 -> 0.537) |
| 8 | Freeze + test | one-time test run on 14 held-out types + stress + MIDV-2019; placeholder fields re-scored | **done**: MIDV-500 test CER 0.636 -> 0.329; MIDV-2019 0.721 -> 0.452 (corrected) |
| 9 | Report | README rebuilt from `results/` only, before/after gallery, `docs/threshold_decision.md`, CLI | every number traceable to a file |

## 7. The thresholding decision (how it will be made)

The candidates span the main families in the literature:

- **Global:** Otsu (1979).
- **Local mean/statistics:** adaptive mean and adaptive Gaussian (OpenCV), Bradley & Roth
  (2007, integral image), Niblack (1986), **Sauvola & Pietikäinen (2000)**, Wolf & Jolion
  (2004, contrast-normalized Sauvola for low-contrast images).
- **Background-surface methods:** Gatos, Pratikakis & Perantonis (2006): estimate the
  background, then threshold the difference. This is the idea behind step 6.
- **Built-in:** Tesseract 5 `thresholding_method` (Otsu / Leptonica adaptive Otsu / Sauvola).
- **Deep methods** (DIBCO winners, e.g. DeepOtsu, DocEnTr) are noted as related work, not
  implemented: they are trained on historical documents, need a GPU and add a dependency
  for an unclear gain on ID cards.

Working hypothesis, to be confirmed or rejected on dev: **background division followed by
Sauvola or Wolf-Jolion**, applied only where it beats grayscale input. These methods adapt
to local contrast (dim and shadowed regions), while Otsu assumes one global light level and
adaptive mean/Gaussian subtracts a fixed constant C that does not scale with contrast.
The final choice is whatever wins on dev, and that is the method that goes into the report.

## 8. Risks

| Risk | Mitigation |
| :-- | :-- |
| Localization fails on hand / keyboard / partial frames | oracle split; report failures; PS reported separately |
| Binarization hurts clean cards (seen before) | Tesseract-internal baselines; gray-vs-binary selection by confidence |
| Guilloche patterns become fake strokes | channel selection + background division before threshold; per-type reporting |
| Low disk on the Windows machine | subsample; one doc type at a time |
| Cloud vs Windows Tesseract versions differ | record versions in every result file; final run on the lab machine |

## 9. Key references

- Arlazarov et al., *MIDV-500*, Computer Optics 43(5), 2019. Bulatov et al., *MIDV-2019*, 2020. Bulatova et al., *MIDV-2020*, Computer Optics 46(2), 2022.
- Otsu, *A threshold selection method from gray-level histograms*, IEEE SMC, 1979.
- Niblack, *An Introduction to Digital Image Processing*, 1986.
- Sauvola & Pietikäinen, *Adaptive document image binarization*, Pattern Recognition 33(2), 2000.
- Wolf & Jolion, *Extraction and recognition of artificial text in multimedia documents*, Pattern Analysis & Applications, 2004.
- Bradley & Roth, *Adaptive thresholding using the integral image*, J. Graphics Tools, 2007.
- Gatos, Pratikakis & Perantonis, *Adaptive degraded document image binarization*, Pattern Recognition 39(3), 2006.
- Trier & Jain, *Goal-directed evaluation of binarization methods*, IEEE TPAMI 17(12), 1995.
- Postl, *Detection of linear oblique structures and skew scan in digitized documents*, ICPR, 1986.
- Smith, *An overview of the Tesseract OCR engine*, ICDAR, 2007.
- Bako et al., *Removing shadows from images of documents*, ACCV, 2016. Lin et al., *BEDSR-Net*, CVPR, 2020 (related work for shadows).
