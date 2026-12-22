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
  Engines with their own text detector only (docTR, EasyOCR, Tesseract); details under
  "Whole-photo comparison" below.

## Engines
Tesseract 5 (reference: base reading on both cards, plus the frozen `final` reading with its
gray ensemble on `card_prep`), EasyOCR, PaddleOCR (`PP-OCRv5_server_rec`), docTR (`crnn_vgg16_bn`
and `parseq`). These four run as **recognition only** on the field crop, so the comparison
isolates what the card looks like, not each engine's text detector. Qwen2.5-VL-3B-Instruct
(fp16 on a T4, fp32 over both T4s if fp16 fails its self-test; prompt picked on dev from three
candidates) gets its own notebook; see "Vision-language model" below.
PaddleOCR runs on the CPU in its own process (its GPU build needs a CUDA library that Kaggle's
image lacks), labelled `paddleocr_cpu`: its accuracy is comparable, its latency is not.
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
5. The test benchmark is run once; a re-run is reported as such.
6. Frames where the document was not found count as errors (empty reading) in every setting,
   so they dilute the preprocessing effect toward zero rather than inflate it.

## Whole-photo comparison (`notebooks/phase_b_whole_photo.ipynb`)
Added 2026-12-19, after the crop-benchmark dev runs and **before** any whole-photo run (rules
7-10); rule 11 was added later, as it says.
The crop benchmark hands every engine the field boxes. This one does not: each engine reads a
whole image with its **own detector and recogniser**, and a field counts by its best-matching
substring of the page text (`bench.page_cer`, the Stage 8 `raw_full` scoring, so a field split
over two text lines is penalised the same way for every engine). Engines: docTR
(`db_resnet50` + `parseq`, and + `crnn_vgg16_bn`; rotated-text and orientation options on, the
strongest setting offered to the raw photo), EasyOCR (`readtext`, boxes put in reading order by
`bench.boxes_to_text`), Tesseract (`--psm 3`, `eng`). PaddleOCR's full pipeline and the VLM are
left out here (CPU Paddle detection on 1920 px photos is too slow to be informative; the VLM has
its own notebook). Inputs per engine: `raw` (camera photo, longest side 1920 px), `card_raw`,
`card_prep`. Three paired effects per engine: `card_prep - raw` (what the whole pipeline is worth
end to end), `card_raw - raw` (finding and straightening), `card_prep - card_raw` (cleaning).
7. The fields scored are those of **every** dev/test frame, found or not. `raw` reads every
   frame; `card_*` inputs score 1.0 on frames where the pipeline did not find the card (rule 6),
   so pipeline failures are paid for in the end-to-end effect. A second table restricted to found
   frames is reported next to it, never instead of it.
8. The page metric and the crop metric are different (the crop metric gives the engine the box),
   so their CERs are never put in one table or compared as if they measured the same thing.
9. Timing here is per image, not per field; pipeline time is the `t_locate + t_preprocess` recorded
   while packing on parallel CPU workers, indicative only.
10. The test pass is one run of each of the three notebooks (crop benchmark, whole photo, VLM),
   all with settings frozen on dev beforehand.
11. **Chance control (added after the run-1 dev results, dev only; a diagnostic, not a decision
   rule).** The page score takes the best-matching substring, so a reader that prints more text
   scores better by luck alone, and the raw photo gives docTR more text than the card does. The
   control scores every frame's fields against the page text the same setting produced for a
   found frame of a *different document type* (`bench.null_control_rows`; frames where the card
   was not found are left out on both sides, so the three inputs are on the same footing): the
   chance floor of that setting, to be read next to the CER on found frames. The first control
   run (2026-12-20) still included unlocated frames; recomputing it on found frames moved every
   floor by at most 0.002 (`results/phase_b/dev_page_diagnostics.json`). Run-1 results were
   obtained before this control existed and are reported as such. The control is reported next
   to the setting's CER and median text length; it changes no verdict already declared, and the
   test cell computes it unchanged for `test` and `midv2019` (added to the cell 2026-12-20).

## Vision-language model (`notebooks/phase_b_qwen_vl.ipynb`, rules fixed 2026-12-20 before any run)
Qwen2.5-VL-3B-Instruct reads the **whole image** like the engines above and is scored with the same
page score (`bench.page_cer`, best-matching substring) on the same three inputs, `raw`, `card_raw`,
`card_prep`, so its numbers sit next to the whole-photo table and never next to the crop table
(rule 8). Setting names are `qwen25vl3b:<input>`.

12. **Inputs and budget.** Every input is resized by the model's own processor to between
   256 and 1280 visual tokens (`min_pixels = 256*28*28`, `max_pixels = 1280*28*28`), so the photo
   and the card get the same budget. Unlocated frames score 1.0 on card inputs (rule 6).
13. **Prompt choice.** Three prompts are fixed here (`docprep.vlm.PROMPTS`: P1 plain "read all the
   text", P2 "identity document, transcribe every piece of text", P3 "keep line breaks, skip what
   is unreadable"). They are tried on a **selection subset of dev: every 5th dev frame, 70
   frames**, on all three inputs. A prompt's score is the mean over the three inputs of the mean
   field CER (`bench.choose_prompt`); the lowest wins, a tie goes to the lower number. The choice
   is made once, by that code, and is not revisited. No further prompt is tried.
14. **Generation.** Greedy decoding, `max_new_tokens = 384`, repetition penalty 1.05 (the value
   the model ships with), batches of images with left padding. The number of generated tokens and
   whether a text hit the 384 limit are recorded for every image (`generations_dev.jsonl`) and
   reported; truncated texts are scored as they are. A batch that does not fit in GPU memory is
   split, which changes nothing but speed.
15. **Precision is engineering, not tuning.** The model is loaded in fp16 on one T4 first. A
   self-test must read a rendered card ("PASSPORT", "SMITH", "4821", "1987"); if loading or the
   self-test fails, the notebook falls back to the next precision and tests again. The precision
   that passes is recorded in the summary and nothing else is varied.
   **Amendment 2026-12-20, after the first dev run and before any result was kept.** That run
   (fp16, self-test passed) is **invalid**: 104 of 350 raw-photo outputs, 13 of 342 `card_raw` and
   5 of 342 `card_prep` outputs were 384 times "!" (an fp16 overflow: the logits turn to NaN and the
   first vocabulary entry wins every step), which the small self-test image could not trigger. Its
   numbers are not results (`results/phase_b/dev_vlm_run1_fp16_INVALID.json`, failed frames in
   `vlm_fp16_failures.json`) and its prompt choice is void. The ladder is now fp16, fp16 with a
   float32 vision tower, fp32 over both GPUs (`docprep.vlm.DTYPES`); a precision is accepted only if
   the self-test passes **and** a canary of 24 dev images, mostly the frames that overflowed in
   run 1, gives no degenerate output (cut at the token limit with no letter or digit,
   `Reading.degenerate`). During the run, a degenerate output rejects that precision at once and the run restarts from
   scratch in the next one (cache kept per precision, never reused across them). The test run uses
   the precision accepted on dev (`FORCE_DTYPE`), no ladder. Prompt choice
   (rule 13) is repeated from scratch in the accepted precision, by the same code on the same
   frames, because the earlier choice came from corrupted outputs; the three prompts are unchanged.
16. **Reporting and latency.** The dev numbers are reported on all 350 frames **and** on the 280
   frames not used for prompt choice. Latency is measured separately, one image at a time (batch
   size 1, including processor and generation, excluding image decoding), on the first 17 located
   dev frames for each input, the first 2 being warm-up (15 timed images per input), with peak GPU memory; the batched run's
   per-image time is not a latency. The test pass (rule 10) needs `PROMPT_ID` set to the chosen
   prompt, runs once, and the guard refuses a second run.

## Localization confidence: read the raw photo when the card position is doubtful (fixed 2026-12-21, before it was applied to any reading)
Dev showed (exploratory) that the pipeline hurts every whole-image reader on the ~10% of found
cards that are in the wrong place and helps or is neutral elsewhere. This rule was written after
seeing that split, before computing what any rule does to the readings, and is tested once in the
single test pass.

17. **Signals.** Only what the pipeline has at run time for the position it actually used (the
   packed quad): `pack_score` (masked template correlation), `pack_aspect_err` (|log| of quad aspect
   over template aspect) and `pack_min_angle` (smallest corner angle), from
   `scripts/loc_signals.py`. Deterministic for a given photo and quad.
18. **Choosing the rule, on dev, from localization alone.** The target is "mislocated": corner error
   above 0.10 of the card diagonal (36 of 342 located dev frames). Candidates: a threshold on one
   signal, or "either of" `pack_score` low or `pack_aspect_err` high. Each is scored by Youden's
   J (share of mislocated frames routed minus share of well-located frames routed); thresholds sit
   halfway between neighbouring dev values. The best single signal is kept unless the two-signal
   rule beats it by at least 0.02 in J; ties go to fewer routed frames. No OCR reading is used to
   choose. Code: `docprep.route.choose_rule`.
19. **What the rule does.** A frame is read from the card (`card_prep`) when the card was found and
   the rule trusts it, and from the raw photo otherwise (including frames where no card was found,
   which rule 6 otherwise scores 1.0). The routed setting is `<engine>:routed`; it is compared with
   `<engine>:raw` and `<engine>:card_prep` by rule 1, per engine, on the same fields. On dev this
   uses the readings already made (whole-photo notebook and Qwen run 2); no new run.
   **Chosen 2026-12-21 (`results/phase_b/dev_route_rule.json`), frozen:** read the raw photo when no
   card was found or `pack_aspect_err > 0.11565`. On dev it routes 32 of 36 mislocated and 3 of 306
   well-located frames (J 0.879); best single alternatives `pack_score < 0.436` (J 0.732) and
   `pack_min_angle < 85.6` (J 0.567); the two-signal rule reached J 0.882, short of the 0.02 margin.
20. **Test.** The test pass computes the same signals for the packed test positions and applies the
   frozen rule unchanged. Its routed numbers are reported next to the existing settings; nothing
   decided earlier changes.

## Frozen for the single test pass (2026-12-21)
Everything below is fixed; the test pass changes none of it and is run once (rule 10).

- **Data:** the Kaggle pack `docprep-bench`, packed at commit `3cd66013` (test 420 frames, 413
  located; MIDV-2019 168, 165 located). Card positions, cards and cleaning are the packed ones.
- **Pipeline:** the frozen Stage 9 pipeline as packed (localization `s3_best`, rectification to
  ISO size at 300 DPI, noise-gated denoising, `color_div31` / `lum_div31`; Tesseract `final`).
- **Crop benchmark** (`notebooks/phase_b_benchmark.ipynb`): Tesseract (base and `final`),
  EasyOCR, docTR `crnn_vgg16_bn` and `parseq`, PaddleOCR on CPU; settings as in the dev runs.
- **Whole photo** (`notebooks/phase_b_whole_photo.ipynb`): docTR parseq / crnn (db_resnet50,
  rotated pages), EasyOCR, Tesseract psm 3; inputs `raw`, `card_raw`, `card_prep`.
- **Qwen2.5-VL-3B** (`notebooks/phase_b_qwen_vl.ipynb`): prompt `P1`, precision `float16_vf32`
  (`FORCE_DTYPE`), transformers 4.57.1, `max_pixels` 1280x28x28, greedy, 384 new tokens.
- **Localization confidence:** read the raw photo when no card was found or
  `pack_aspect_err > 0.11565` (rule 19); signals from `scripts/loc_signals.py --set test|midv2019
  --frozen-rule-confirmed` (computed once), applied by `scripts/route_report.py`, which reproduces
  the dev numbers of `results/phase_b/dev_route_rule.json` exactly.
- **Analysis:** decision rule 1 per effect; chance control (rule 11) in the whole-photo and Qwen
  test cells; `19_esp_drvlic` is diagnosed only afterwards and reported as post-hoc.

Procedure: signals on the PC (`--set test`, `--set midv2019`); then each notebook once on Kaggle
with `TEST_ONLY = True` and `FROZEN_CONFIRMED = True` (Qwen also `FORCE_DTYPE = "float16_vf32"`,
`PROMPT_ID_FROZEN = "P1"`); then `route_report.py --set test` and `--set midv2019`. In test-only
mode the dev cells are skipped and the test cell builds its own effect list with the dev formula;
on the sample pack its summary is identical to the old dev-then-test flow (all three notebooks).

## Test results: the single pass (2026-12-21)
Run once with everything above frozen (Kaggle, repo commit `03935147`, `TEST_ONLY` sessions);
every summary recomputed from its fields CSV with 0 mismatches. Test = the 14 MIDV-500 document
types never used for tuning, 420 frames, 3858 fields; MIDV-2019 = the same types under distortion and low light, 168
frames, 1644 fields. Page CER (whole image, best-matching substring) unless marked crop.
The types are not completely fresh: Tesseract and the pipeline were already run on them once in
Stage 8, and localization needs each type's template image. Nothing was tuned on them.
Files: `results/phase_b/test_{crop,page,vlm}_summary.json`, `route_{test,midv2019}.json`.

| Whole image, test | raw photo | pipeline card | card with confidence rule |
|---|---|---|---|
| Qwen2.5-VL-3B | 0.118 | 0.108 | **0.097** |
| docTR parseq | **0.139** | 0.178 | 0.158 |
| docTR crnn | **0.143** | 0.185 | 0.163 |
| EasyOCR | **0.295** | 0.311 | **0.295** |
| Tesseract | 0.643 | **0.302** | 0.305 |

Verdicts (rule 1) and whether they repeat the dev verdict:
- **Tesseract:** the pipeline helps, whole image `card_prep - raw` -0.341 [-0.390, -0.292], crop
  `final - card_raw` -0.023 [-0.031, -0.015]. Same as dev.
- **docTR (both), EasyOCR, whole image:** the pipeline hurts end to end (+0.040, +0.042, +0.016).
  Same as dev. Crop: crnn, EasyOCR and PaddleOCR hurt (same as dev); parseq crop
  -0.0023 [-0.0047, 0.0001] is not distinguishable from zero (dev said "helps": **not repeated**).
- **Qwen2.5-VL-3B:** pipeline alone not distinguishable from zero (-0.010 [-0.032, 0.009]), as on dev.
  **With the confidence rule it helps:** routed vs raw -0.021 [-0.041, -0.006], routed vs card
  -0.011 [-0.022, -0.003]. Same verdicts as dev; the rule's main claim holds on types never used for tuning.
- **Confidence rule, other engines:** it recovers most of the card penalty (routed vs card helps for
  docTR -0.021 / -0.020 and EasyOCR -0.016) but docTR is still better on the raw photo; for Tesseract
  routed vs card is not distinguishable from zero (+0.004; dev said "hurts"). Localization: 32 of 45
  mislocated test frames routed (dev 32 / 36), 4 of 368 well-located.
- **MIDV-2019:** Tesseract still gains a lot from the pipeline (-0.334); docTR is still hurt; Qwen
  and EasyOCR show no difference. **The confidence rule does not transfer:** it routes 40 of 154
  well-located frames, all of them `distorted`, and costs Tesseract +0.099 [0.050, 0.157] against
  the card. Post-hoc (`test_posthoc.json`): these are flat cards shot at a steep
  angle (strong projective distortion, arXiv 1910.04009), not bent ones. `pack_aspect_err` compares
  side lengths measured in the photo, and perspective shortens the far sides, so a correctly found
  card looks wrongly shaped: median aspect error 0.127 on the 74 well-located `distorted` frames
  against 0.014 on the test split and 0.012 on `low_light`, where none is wrongly routed. The signal
  ignores perspective; correcting that is a Phase E item. (Corrected 2026-12-22: this paragraph
  first blamed bent cards, without checking.)
- Chance floors on found frames stay 0.54-0.60 for every engine and input except Tesseract on the
  raw photo (0.84 / 0.67); no comparison above is driven by matching luck.

## Known open issue: `19_esp_drvlic`
**Diagnosed after the test pass (post-hoc, `results/phase_b/test_posthoc.json`):** it is neither a
localization problem (5 of 30 frames mislocated, like the rest) nor a recognition problem (crop
`tesseract:final` 0.346 against 0.329 for the other test types). It is Tesseract's own page layout
analysis on this card: whole-image CER 0.571 on the cleaned card against 0.280 for the other types,
while docTR (0.178 / 0.178) and Qwen (0.123 / 0.106) read it like any other card.

`TS19_15` is located correctly (template match 0.854) yet every field reads as noise. This type
is in the **test** split, so it is not inspected or fixed before the test run: doing so would
tune the pipeline on test data. It stays in every benchmark number as it is. After the test run
it is diagnosed (field boxes or orientation of that template) and any fix is reported separately
as a post-hoc result, never folded into the benchmark. Dev types are checked for the same
symptom first (a type where every field reads as noise despite a good template match).
**Dev check done 2026-12-20** (audit; `results/phase_b/dev_page_diagnostics.json`, section
`localization`): no dev type has the symptom on all its frames (worst type for docTR parseq
on the whole card: mean CER 0.487), but single frames do. Of 337
found dev frames with fields, 31 are mislocated (largest corner error above 10% of the card
diagonal; 24 of them `partial`), which is the Stage 3 localization weakness, and a few well-located
frames are still unreadable to docTR on the card (e.g. `HS04_15`, `CA20_15`, `HS28_15`). Whether
`TS19_15` is a mislocation or a field-box problem is decided only after the test run.
