# Phase B: does preprocessing help modern OCR engines too?

Written **before** any engine was run on the benchmark data. Rules below are fixed; anything
changed later is reported as a deviation.

## Question
Stages 0-9 showed that the pipeline halves Tesseract's field error. Phase B asks whether that
holds for stronger recognisers (deep-learning OCR engines and a vision-language model), and
what each engine costs in time and GPU memory.

## Data (built by `scripts/pack_for_kaggle.py`, uploaded as a private Kaggle dataset)
| Set | Frames | Use |
|---|---|---|
| `dev` | 35 dev document types, frame 15 of each clip (350) | choose prompts and settings, look at errors |
| `test` | 14 test document types, all 30 frames each (420) | run **once** |
| `midv2019` | the same 14 types, low light and distortion (168) | run **once** |

Same fields as Stage 8: Latin-script, scoreable (`Field.scoreable`), fully inside the camera
frame. Images are JPEG (quality 92). Check made on the Chilean ID: re-reading the packed cards
gives field CER 0.083 against 0.086 for the in-memory cards, so compression does not matter.

## Inputs compared (per field box; the box is the same for every engine)
- **card_raw**: document found and straightened, no cleaning.
- **card_prep**: card_raw + noise-gated denoising + background division (the frozen pipeline).
- **raw photo, whole page** (the "before" of the brief): the engine reads the full camera photo,
  a field counts by its best-matching substring of the page text (as `raw_full` in Stage 8).
  Engines with a layout step or a VLM only; recogniser-only models are skipped here.

## Engines
Tesseract 5 (reference: base reading on both cards, plus the frozen `final` reading with its
gray ensemble on `card_prep`), EasyOCR, PaddleOCR (`PP-OCRv5_server_rec`), docTR (`crnn_vgg16_bn`
and `parseq`). These four run as **recognition only** on the field crop, so the comparison
isolates what the card looks like, not each engine's text detector. Qwen2.5-VL-3B-Instruct
(4-bit if needed to fit a T4; prompt picked on dev from three candidates) gets its own notebook.
Notebook: `notebooks/phase_b_benchmark.ipynb` (engines) over `src/docprep/bench.py`.

## Metrics
- Primary: field CER, same definition as before (`docprep.metrics.field_cer`: upper-case,
  diacritics stripped, capped at 1). Secondary: exact match.
- Preprocessing effect per engine: paired difference `CER(card_prep) - CER(card_raw)` over the
  same fields, 95% cluster bootstrap CI over clips.
- Cost: median and p95 time per field (batch size 1, 10 warm-up reads discarded), time for the
  whole card for the VLM, peak GPU memory (`torch.cuda.max_memory_allocated`), plus the
  preprocessing time already in `frames.jsonl` (`t_locate`, `t_preprocess`).

## Decision rules (fixed in advance)
1. An engine **benefits** from preprocessing if the upper end of the CI of
   `CER(card_prep) - CER(card_raw)` is below 0 on the test set; it is **hurt** if the lower end
   is above 0; otherwise the effect is reported as **not distinguishable from zero**.
2. Nothing is tuned on test or MIDV-2019. Prompts, thresholds and engine options are set on dev
   and frozen in the notebook before the test cell is run.
3. Every engine is run on test; no engine is dropped after seeing test numbers.
4. Before any engine result is trusted, the Kaggle Tesseract run on the packed images must land
   within the CI of the local Stage 8 numbers (`reference/stage8_fields_*_test.csv`); if not,
   the difference is explained first. This check runs Tesseract only, on every 3rd test frame
   (`tesseract:final` against Stage 8 `final`, `tesseract:card_raw` against `abl_no_preproc`).
   Those Stage 8 numbers are already published, so no decision depends on it; no other engine
   touches test before the dev settings are frozen.
6. Frames where the document was not found count as errors (empty reading) in every setting,
   so they dilute the preprocessing effect toward zero rather than inflate it.
5. The test benchmark is run once; a re-run is reported as such.

## Known open issue: `19_esp_drvlic`
`TS19_15` is located correctly (template match 0.854) yet every field reads as noise. This type
is in the **test** split, so it is not inspected or fixed before the test run: doing so would
tune the pipeline on test data. It stays in every benchmark number as it is. After the test run
it is diagnosed (field boxes or orientation of that template) and any fix is reported separately
as a post-hoc result, never folded into the benchmark. Dev types are checked for the same
symptom first (a type where every field reads as noise despite a good template match).
