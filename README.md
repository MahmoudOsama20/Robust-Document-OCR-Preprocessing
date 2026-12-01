# Robust Document OCR Preprocessing Pipeline

[![Python 3.12](https://img.shields.io/badge/python-3.12-blue.svg)](https://www.python.org/downloads/release/python-3120/)
[![Package Manager: uv](https://img.shields.io/badge/packaging-uv-purple.svg)](https://docs.astral.sh/uv/)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

An end-to-end, empirical document OCR preprocessing library and CLI designed to rescue Tesseract recognition failures on mobile phone captures of ID cards (rotated, dim, cast-shadowed). Validated on the MIDV-500 dataset under a strict, leakage-safe cross-document evaluation protocol.

---

## 1. Problem Statement
When mobile camera captures of identity documents are fed directly into Tesseract OCR without preprocessing, OCR recognition frequently collapses:
1. **Skew & Tilt**: Handheld smartphone captures introduce arbitrary rotations ($\pm 3^\circ$ to $\pm 12^\circ$), causing Tesseract's single-line segmentation (`--psm 7`) to miss baseline alignment and return empty text.
2. **Harsh Cast Shadows**: Uneven direct sunlight or indoor lighting creates non-uniform illumination gradients across text fields. Standard global binarization (such as Global Otsu) segments the entire shadowed region as solid black foreground.
3. **Low Contrast & Sensor Noise**: Sensor noise in dim conditions produces salt-and-pepper artifacts that get misrecognized as punctuation or garbled characters.

This repository provides an explainable, modular preprocessing pipeline (Median Denoising + Adaptive Gaussian Binarization + Text Polarity Enforcement) that recovers lost character accuracy under stress, backed by rigorous empirical benchmarks with zero invented metrics.

---

## 2. Preprocessing Architecture

```mermaid
flowchart LR
    A["Raw ID Crop<br/>(BGR/Grayscale)"] --> B["Median Denoise<br/>(ksize: 3)"]
    B --> C["Adaptive Gaussian Binarize<br/>(Block Size: 31, C: 5.0)"]
    C --> D["Text Polarity Check<br/>(Dark-on-Light Guarantee)"]
    D --> E["Tesseract OCR<br/>(v5.4.0 --oem 3 --psm 7)"]
```

### Core Modules (`src/docprep/`):
* **`binarize.py`**: Adaptive Gaussian thresholding ($T(x,y) = \mu_{gauss}(x,y) - C$) with local window $31\times 31$ and $C=5.0$, outperforming uniform box-mean filtering and Global Otsu under non-uniform illumination. Includes border-intensity polarity checking (`ensure_dark_text_on_light`) to guarantee dark text on light background.
* **`denoise.py`**: Non-linear median filtering ($k=3$) applied *before* thresholding (`denoise_order: before_threshold`) to suppress sensor salt-and-pepper noise while preserving sharp font stroke boundaries.
* **`deskew.py`**: Coarse-to-fine horizontal projection-profile search across candidate angles in $[-15^\circ, 15^\circ]$ (coarse step $1.0^\circ$, fine step $0.5^\circ$), with border-replication rotation. A threshold filter ($T=2.0^\circ$) skips rotation on rectilinear text to avoid interpolation blur.
* **`pipeline.py`**: Config-driven pipeline orchestrator supporting full ablation toggles for every individual stage.

---

## 3. Empirical Results & Comparative Evaluation

> [!IMPORTANT]
> **Headline Finding**:
> "On real rectified crops (S1) the frozen pipeline did NOT beat the raw-color baseline on the test partition (+0.067 CER, CI [0.025, 0.114]); on synthetic degradations (S2) it reduced CER by 0.138 (CI [-0.190, -0.081]). Dev improvement on S1 did not generalize."

All experiments were conducted with Tesseract v5.4.0 (Windows UB-Mannheim build) on the MIDV-500 dataset under a strict **leakage-safe protocol**:
* **Dev partition (8 document types, 3,850 crops per set)**: Parameter tuning and candidate selection were performed solely on dev (`01_alb_id`, `02_aut_drvlic_new`, `04_aut_id`, `07_chl_id`, `14_deu_id_new`, `19_esp_drvlic`, `20_esp_id_new`, `30_ita_drvlic`).
* **Test partition (4 fresh document types, 1,900 crops per set)**: Completely unseen types (`10_cze_id`, `12_deu_drvlic_new`, `22_est_id`, `23_fin_drvlic`) evaluated **once** with frozen parameters.
* **Scope**: Threshold-method comparisons (Otsu vs adaptive mean vs adaptive Gaussian) were conducted **on dev only**; the test partition validated only the frozen choice. Deskew has evidence **only on synthetic rotation**.
* **Evaluation Sets**:
  * **S1 Real**: Camera crops with natural perspective, lighting, and sensor degradations.
  * **S2 Synthetic Stress**: Deterministic rotations $\pm 3^\circ, \pm 7^\circ, \pm 12^\circ$, gamma darkening $\gamma \in \{1.5, 2.2\}$, shadow gradients, and blur.

---

### 3.1 Final Unseen Test Partition Performance (`results/FINAL_summary_test.csv`)
Evaluated once on the 4 unseen test document types across 1,900 crops on S1 and 1,900 crops on S2. All 95% confidence intervals are computed via clustered bootstrap (2,000 resamples across the 40 test clips).

#### S1 Real Captures (Test Partition, 1,900 crops)
| Exp ID | Configuration | Macro CER | Micro CER [95% Clustered CI] | Macro WER | Exact Match Rate | Mean Conf | Mean Time |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`FINAL_E0_gray`** | Baseline Grayscale | 0.3895 | 0.3885 [0.3134, 0.4650] | 0.7870 | 33.00% | 58.31% | 246.0 ms |
| **`FINAL_E0_color`** | Baseline Raw Color | **0.3762** | **0.3759 [0.3035, 0.4497]** | **0.7847** | 32.00% | 58.53% | 253.6 ms |
| **`FINAL_pipeline`** | **Frozen Pipeline (a)** | 0.4389 | 0.4430 [0.3550, 0.5287] | 0.7935 | **32.68%** | 50.80% | 221.7 ms |
| `FINAL_candidate_c2` | Candidate (c2) ($T=2.0^\circ$) [Reported] | 0.4523 | 0.4557 [0.3689, 0.5397] | 0.8024 | 31.63% | 49.91% | 254.9 ms |
| `FINAL_E8` | Full Pipeline (E8) [Reported] | 0.4610 | 0.4648 [0.3777, 0.5478] | 0.8570 | 28.11% | 47.64% | 248.4 ms |

#### S2 Synthetic Stress (Test Partition, 1,900 crops)
| Exp ID | Configuration | Macro CER | Micro CER [95% Clustered CI] | Macro WER | Exact Match Rate | Mean Conf | Mean Time |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`FINAL_E0_gray`** | Baseline Grayscale | 0.8142 | 0.8179 [0.7782, 0.8555] | 1.2676 | 4.84% | 38.10% | 221.6 ms |
| **`FINAL_E0_color`** | Baseline Raw Color | 0.8159 | 0.8193 [0.7783, 0.8579] | 1.2833 | 4.74% | 38.29% | 251.3 ms |
| **`FINAL_pipeline`** | **Frozen Pipeline (a)** | **0.6755** | **0.6813 [0.6104, 0.7496]** | 1.2423 | **12.21%** | 31.92% | 215.7 ms |
| `FINAL_candidate_c2` | Candidate (c2) ($T=2.0^\circ$) [Reported] | 0.6384 | 0.6437 [0.5657, 0.7173] | **1.1778** | 12.79% | 33.87% | 242.7 ms |
| `FINAL_E8` | Full Pipeline (E8) [Reported] | 0.6852 | 0.6892 [0.6199, 0.7535] | 1.1811 | 7.47% | 24.76% | 233.5 ms |

---

### 3.2 Paired Statistical Significance & Findings (`results/FINAL_paired_diff_test.csv`)

* **On S1 Real Captures**:
  * **Finding**: The pipeline does **not** beat `E0_color` on S1 test. Paired difference vs `E0_color` is **+0.0670** [95% CI: 0.0254, 0.1135]. Paired difference vs `E0_gray` is **+0.0544** [95% CI: 0.0061, 0.1064]. Exact match rate remains comparable: 32.68% for the pipeline vs 32.00% for `E0_color` (+0.0068 [-0.0281, 0.0439]).
  * *Context*: On real rectified crops under normal ambient illumination, the raw-color baseline achieved lower CER than explicit binarization. [HYPOTHESIS]: Binarization may thin delicate character serifs and segment textured card backgrounds into false strokes, whereas processing raw color crops avoided these thresholding artifacts on these specific document designs.
* **On S2 Synthetic Stress (Shadows, Darkening, Rotation)**:
  * **Significant Recovery**: The pipeline strongly and statistically significantly outperforms baseline OCR: paired CER difference vs `E0_color` is **-0.1379** [95% CI: -0.1896, -0.0806].
  * **Exact Match Rate More Than Doubled**: Exact match rate jumped from **4.74%** to **12.21%** (+7.47 percentage points [95% CI: +5.26%, +9.84%]).

---

### 3.3 Per-Document-Type Test CER Breakdown (`results/FINAL_per_doctype_cer_test.csv`)

| Document Type | Set | E0 Color CER | E0 Gray CER | Frozen Pipeline CER | Diff vs E0 Color | Candidate (c2) CER | E8 CER |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`10_cze_id`** (Czech ID) | S1 | 0.4241 | 0.4609 | **0.4217** | **-0.0024** | 0.4356 | 0.4454 |
| **`10_cze_id`** (Czech ID) | S2 | 0.9341 | 0.9282 | **0.6723** | **-0.2618** | 0.6318 | 0.6980 |
| **`12_deu_drvlic_new`** (German License) | S1 | 0.4083 | 0.3823 | 0.6470 | +0.2387 | 0.6498 | 0.6649 |
| **`12_deu_drvlic_new`** (German License) | S2 | 0.8328 | 0.8365 | 0.9116 | +0.0788 | 0.8894 | 0.8772 |
| **`22_est_id`** (Estonian ID) | S1 | 0.3807 | 0.4086 | **0.3624** | **-0.0182** | 0.3871 | 0.3895 |
| **`22_est_id`** (Estonian ID) | S2 | 0.7523 | 0.7455 | **0.5648** | **-0.1875** | 0.5378 | 0.6076 |
| **`23_fin_drvlic`** (Finnish License) | S1 | 0.2918 | 0.3064 | 0.3246 | +0.0329 | 0.3367 | 0.3442 |
| **`23_fin_drvlic`** (Finnish License) | S2 | 0.7445 | 0.7467 | **0.5533** | **-0.1912** | 0.4945 | 0.5578 |

*Descriptive Post-hoc Finding*: `12_deu_drvlic_new` accounts for most of the S1 net loss (+0.2387 vs E0-color). **[HYPOTHESIS]**: This degradation is hypothesized to be caused by fine pink security guilloche fibers segmenting into spurious character strokes under adaptive thresholding; however, note that `02_aut_drvlic_new` has a similar pink background and improved on dev (-0.0995 CER vs E0-color). On 2 of 4 test types (`10_cze_id` -0.0024, `22_est_id` -0.0182), the pipeline slightly reduced CER on S1. On S2, the pipeline achieved massive CER reductions on 3 of 4 types (-0.2618 on Czech ID, -0.1875 on Estonian ID, -0.1912 on Finnish License).

---

### 3.4 Post-Hoc Secondary Metric: Macro CER Capped at 1.0 (`results/post_hoc_capped_cer_test.csv`)
> [!NOTE]
> **[POST-HOC]**: To verify robustness against extreme outliers (per-crop CER > 1.0), Macro CER was computed with individual crop CER capped at 1.0:

| Set | Configuration | N | Macro CER (Uncapped) | Macro CER (Capped at 1.0) | Mean CER (Capped at 1.0) | Capped Diff vs E0-color |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **S1 Real** | `E0_gray` | 1,900 | 0.3895 | 0.3797 | 0.3782 | +0.0116 |
| **S1 Real** | `E0_color` | 1,900 | 0.3762 | **0.3682** | **0.3676** | — |
| **S1 Real** | **Frozen Pipeline** | 1,900 | 0.4389 | 0.4238 | 0.4279 | +0.0556 |
| --- | --- | --- | --- | --- | --- | --- |
| **S2 Synthetic** | `E0_gray` | 1,900 | 0.8142 | 0.7888 | 0.7913 | -0.0011 |
| **S2 Synthetic** | `E0_color` | 1,900 | 0.8159 | 0.7899 | 0.7921 | — |
| **S2 Synthetic** | **Frozen Pipeline** | 1,900 | 0.6755 | **0.6543** | **0.6597** | **-0.1356** |

---

### 3.5 Preprocessing-Only Latency Benchmark (`results/preprocessing_latency_benchmark.csv`)
Measured single-threaded on 200 unseen test crops (image preprocessing only, excluding Tesseract OCR):
* **Mean Latency**: **0.18 ms** ($\sigma = 0.15\text{ ms}$)
* **Median Latency**: **0.11 ms**
* **95th Percentile ($p_{95}$)**: **0.45 ms**
* **Min / Max Latency**: 0.07 ms / 0.86 ms

---

### 3.6 Dev Partition Performance (`results/summary_experiments_dev.csv`)
Evaluated across all 3,850 crops per set on the 8 dev document types:

| Exp ID | Configuration | Set | Macro CER | Micro CER [95% Clustered CI] | Exact Match | Mean Time |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **E0** | Baseline Grayscale | S1 | 0.5062 | 0.5104 [0.4544, 0.5660] | 31.77% | 207.7 ms |
| **E0-color** | Baseline Raw Color | S1 | 0.4775 | 0.4807 [0.4270, 0.5343] | 33.04% | 221.2 ms |
| **E2** | Global Otsu | S1 | 0.5053 | 0.5094 [0.4519, 0.5668] | 29.45% | 159.2 ms |
| **E4** | Adaptive Gaussian (b=31, C=5) | S1 | 0.4456 | 0.4485 [0.3913, 0.5053] | 32.08% | 225.0 ms |
| **E7 (Before)**| **Median Denoise + Adaptive Gaussian [Winner]** | **S1** | **0.4410** | **0.4442 [0.3871, 0.5024]** | **32.94%** | **168.9 ms** |
| --- | --- | --- | --- | --- | --- | --- |
| **E0** | Baseline Grayscale | S2 | 0.8050 | 0.8098 [0.7809, 0.8371] | 5.95% | 203.4 ms |
| **E0-color** | Baseline Raw Color | S2 | 0.8103 | 0.8148 [0.7863, 0.8415] | 6.10% | 171.1 ms |
| **E2** | Global Otsu | S2 | 0.9336 | 0.9366 [0.9187, 0.9525] | 1.48% | 170.9 ms |
| **E4** | Adaptive Gaussian (b=31, C=5) | S2 | 0.6663 | 0.6714 [0.6301, 0.7123] | 12.08% | 175.8 ms |
| **E7 (Before)**| **Median Denoise + Adaptive Gaussian [Winner]** | **S2** | **0.6800** | **0.6852 [0.6447, 0.7254]** | **11.14%** | **197.7 ms** |

---

## 4. Visual Before / After Gallery

Selected deterministically by rule from the dev partition (4 wins, 4 ties, 4 losses per set; recorded in [`results/before_after_examples.csv`](results/before_after_examples.csv)):

### Example 1: Rescuing Degraded Single-Character Field (Win on S1 Real)
![S1 Win Example 1](results/gallery/S1_WIN_01_01_alb_id_HS_HS01_01_field09.png)
* **Ground Truth**: `F`
* **Before OCR**: `'i a'` (Failed, CER: `3.000`)
* **After OCR**: `'F'` (Exact Match, CER: `0.000`)

### Example 2: Rescuing Rotated Category Code (Win on S2 Synthetic Stress)
![S2 Win Example 2](results/gallery/S2_WIN_02_30_ita_drvlic_CA_CA30_11_field10_S2.png)
* **Ground Truth**: `B`
* **Before OCR**: `'la]'` (Corrupted, CER: `3.000`)
* **After OCR**: `'B'` (Exact Match, CER: `0.000`)

### Example 3: Clean Baseline Degraded by Binarization (Loss on S1 Real)
![S1 Loss Example 3](results/gallery/S1_LOSS_11_04_aut_id_PS_PS04_21_field06.png)
* **Ground Truth**: `F`
* **Before OCR**: `'F'` (Exact Match, CER: `0.000`)
* **After OCR**: `'hu'` (Corrupted, CER: `2.000`)
* *[HYPOTHESIS]*: Over-thinning of single-character stroke in Austrian ID card under thresholding.

### Example 4: Substrate Noise Causing OCR Hallucination (Loss on S2 Synthetic Stress)
![S2 Loss Example 4](results/gallery/S2_LOSS_12_30_ita_drvlic_HA_HA30_16_field07_S2.png)
* **Ground Truth**: `MIT-UCO`
* **Before OCR**: `'MCO'` (Partial Match, CER: `0.571`)
* **After OCR**: `'PNR ELSTOI o |'` (Corrupted, CER: `1.857`)
* *[HYPOTHESIS]*: Plastic card texture amplified into false character strokes under heavy shadow gradient.

---

## 5. Quickstart & CLI Usage

### Installation
Ensure Python 3.12 and `uv` are installed:
```powershell
uv python pin 3.12
uv sync
```

### CLI Before/After Demonstrations (Measured Outputs)

#### Demo 1: Rescuing Degraded Field on S1 (Win)
```powershell
uv run python -m docprep.cli --input data/derived/crops/S1/01_alb_id_HS_HS01_01_field09.png --output results/cli_demo --config configs/pipeline.yaml --ocr
```
**Output:**
```text
Processing 1 image(s) using docprep pipeline...

--- 01_alb_id_HS_HS01_01_field09.png ---
  BEFORE OCR: 'i a' (conf: 33.5%)
  AFTER  OCR: 'F' (conf: 66.0%)
  Saved to:   results\cli_demo\01_alb_id_HS_HS01_01_field09.png (time: 11.0 ms)

Done! Processed 1 image(s). Outputs saved to: results\cli_demo
```

#### Demo 2: Rescuing Rotated Italian License Field on S2 (Win)
```powershell
uv run python -m docprep.cli --input data/derived/crops/S2/30_ita_drvlic_CA_CA30_11_field10_S2.png --output results/cli_demo --config configs/pipeline.yaml --ocr --lang ita
```
**Output:**
```text
Processing 1 image(s) using docprep pipeline...

--- 30_ita_drvlic_CA_CA30_11_field10_S2.png ---
  BEFORE OCR: 'la]' (conf: 65.0%)
  AFTER  OCR: 'B' (conf: 89.0%)
  Saved to:   results\cli_demo\30_ita_drvlic_CA_CA30_11_field10_S2.png (time: 11.1 ms)

Done! Processed 1 image(s). Outputs saved to: results\cli_demo
```

#### Demo 3: Textured Background Interference on S2 (Loss)
```powershell
uv run python -m docprep.cli --input data/derived/crops/S2/30_ita_drvlic_HA_HA30_16_field07_S2.png --output results/cli_demo --config configs/pipeline.yaml --ocr --lang ita
```
**Output:**
```text
Processing 1 image(s) using docprep pipeline...

--- 30_ita_drvlic_HA_HA30_16_field07_S2.png ---
  BEFORE OCR: 'MCO' (conf: 11.0%)
  AFTER  OCR: 'PNR ELSTOI o |' (conf: 37.0%)
  Saved to:   results\cli_demo\30_ita_drvlic_HA_HA30_16_field07_S2.png (time: 10.8 ms)

Done! Processed 1 image(s). Outputs saved to: results\cli_demo
```

### Batch Processing a Directory
```powershell
uv run python -m docprep.cli --input path/to/crops_dir/ --output results/batch_output/ --config configs/pipeline.yaml
```

---

## 6. End-to-End Reproduction

```powershell
# Execute full reproduction pipeline
powershell -ExecutionPolicy Bypass -File scripts/reproduce_all.ps1

# Run unit tests
uv run pytest -q
```

---

## 7. Limitations

1. **S2 Baseline Has No Illumination Normalization**: In the S2 synthetic stress evaluation, baseline models (E0 gray, E0 color) were run directly on stressed crops without illumination normalization; a CLAHE (Contrast Limited Adaptive Histogram Equalization) baseline was not evaluated.
2. **Only 4 Test Document Types**: The unseen test partition evaluated 4 document types (1,900 crops per set).
3. **Ground-Truth-Assisted Geometry**: All crops were rectified using ground-truth card boundary quad annotations from MIDV-500, rather than an automated card detection or quad estimation network.
4. **Latin-Script Document Types Only**: Evaluated exclusively on Latin-script identity documents (English, German, Spanish, Albanian, Czech, Estonian, Finnish, Italian). Performance on non-Latin scripts (Cyrillic, Arabic, Chinese) remains **UNVERIFIED**.
5. **Parameters Chosen on a 100-Crop Subsample**: Adaptive thresholding hyperparameters (`block_size=31`, `C=5.0`) were chosen on a 100-crop subsample of the dev set to bound computational overhead during initial 12-point parameter sweeps.
6. **Deskew Supported Only by Synthetic Rotation**: Deskew was validated exclusively on synthetic rotations ($S2$ rotations in $\pm 3^\circ, \pm 7^\circ, \pm 12^\circ$). For real-world skewed captures without homography rectification, an unrectified real-skew set (S3) was not built; this is future work.
7. **2 of 8 Dev Types Got Worse on S1**: In the 8-document dev evaluation on real captures, 2 document types experienced higher CER when binarized: `07_chl_id` (+0.0139 CER) and `14_deu_id_new` (+0.0278 CER), demonstrating that adaptive binarization is not universally beneficial on clean, pre-rectified cards.
8. **12_deu_drvlic_new Accounts for Most S1 Test Loss [POST-HOC]**: On the test partition, `12_deu_drvlic_new` (+0.2387 CER vs E0-color) accounts for most of the net S1 degradation. **[HYPOTHESIS]**: It is hypothesized that fine pink security guilloche fibers segment into spurious character strokes under adaptive thresholding; however, note that `02_aut_drvlic_new` has a similar pink background and improved on dev (-0.0995 CER vs E0-color).

---

## 8. Evidence & Citation Audit

Every figure and metric reported in this project originates directly from script outputs under `results/`:

| Artifact | Source File | Description |
| :--- | :--- | :--- |
| **PSM Selection** | [`results/psm_comparison_dev.csv`](results/psm_comparison_dev.csv) | CER/Confidence comparison justifying single-line PSM 7 over PSM 13/8 |
| **Baseline Performance** | [`results/summary_E0_dev.csv`](results/summary_E0_dev.csv) | E0 Grayscale and E0 Raw Color dev metrics on S1 and S2 (3,850 crops) |
| **Grid Search Matrices** | [`results/grid_adaptive_gaussian_dev.csv`](results/grid_adaptive_gaussian_dev.csv) | 12-parameter sensitivity grid for Adaptive Gaussian |
| **All Dev Experiments** | [`results/summary_experiments_dev.csv`](results/summary_experiments_dev.csv) | Master table across 29 experimental runs (E0 to E8 and ablations) |
| **Visual Montages** | [`results/before_after_examples.csv`](results/before_after_examples.csv) | 24 rule-based win/tie/loss comparisons with rendered PNG strips |
| **Final Test Run** | [`results/FINAL_summary_test.csv`](results/FINAL_summary_test.csv) | Evaluated once on unseen 4-doctype test partition (1,900 crops per set) |
| **Bootstrap CIs** | [`results/FINAL_paired_diff_test.csv`](results/FINAL_paired_diff_test.csv) | Paired difference bootstrap 95% confidence intervals (2,000 resamples) |
| **Per-Doctype Test** | [`results/FINAL_per_doctype_cer_test.csv`](results/FINAL_per_doctype_cer_test.csv) | Per-document-type test breakdown across 4 test types |
| **Post-Hoc Capped CER** | [`results/post_hoc_capped_cer_test.csv`](results/post_hoc_capped_cer_test.csv) | Post-hoc secondary metric with CER capped at 1.0 |
| **Latency Benchmark** | [`results/preprocessing_latency_benchmark.csv`](results/preprocessing_latency_benchmark.csv) | Preprocessing-only latency on 200 test crops (single-threaded) |
| **Methodology Rationale** | [`docs/threshold_decision.md`](docs/threshold_decision.md) | Exhaustive decision document comparing thresholding techniques |
