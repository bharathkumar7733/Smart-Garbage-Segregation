# Deployment Readiness Review — Smart Waste Segregation Assistant

**Branch:** `feature/realwaste-integration`  
**Repository:** [Smart-Garbage-Segregation](file:///C:/smart-waste-segregation/Smart-Garbage-Segregation)  
**Review Date:** `2026-11-30`  
**Source Artifacts Reviewed:**  
- [RETRAINING_COMPARISON_REPORT.md](file:///C:/smart-waste-segregation/Smart-Garbage-Segregation/results/evaluation/RETRAINING_COMPARISON_REPORT.md)  
- [metrics.json](file:///C:/smart-waste-segregation/Smart-Garbage-Segregation/results/evaluation/metrics.json) & [summary.csv](file:///C:/smart-waste-segregation/Smart-Garbage-Segregation/results/evaluation/summary.csv)  
- [training_history_mobilenetv2.json](file:///C:/smart-waste-segregation/Smart-Garbage-Segregation/results/training_history_mobilenetv2.json), [training_history_mobilenetv2_trashnet_v2.json](file:///C:/smart-waste-segregation/Smart-Garbage-Segregation/results/training_history_mobilenetv2_trashnet_v2.json), [training_history_mobilenetv2_combined.json](file:///C:/smart-waste-segregation/Smart-Garbage-Segregation/results/training_history_mobilenetv2_combined.json)  
- [Deployment/app.py](file:///C:/smart-waste-segregation/Smart-Garbage-Segregation/Deployment/app.py), [Deployment/inference.py](file:///C:/smart-waste-segregation/Smart-Garbage-Segregation/Deployment/inference.py), [Deployment/utils.py](file:///C:/smart-waste-segregation/Smart-Garbage-Segregation/Deployment/utils.py), [Deployment/disposal.py](file:///C:/smart-waste-segregation/Smart-Garbage-Segregation/Deployment/disposal.py)

> **Scope & Safety Status:** Read-only audit + review generation only. `Deployment/app.py`, `Deployment/inference.py`, model checkpoints, historical results, and test sets were **not modified**, and no commits or pushes were made.

---

## 1. Per-Class Precision, Recall, and F1 Comparison (All 4 Models × Both Test Sets)

### 1.1 Overall Reference (`TrashNet test` `n = 343` vs `RealWaste test` `n = 537`)

| Model | Test Set | Accuracy | Macro Precision | Macro Recall | Macro F1 | Weighted F1 | Median Latency |
|---|---|---:|---:|---:|---:|---:|---:|
| `Baseline Custom CNN (original)` | `TrashNet test` | 53.35% | 46.07% | 43.92% | 44.16% | 52.25% | 224.21 ms |
| `MobileNetV2 (original)` | `TrashNet test` | 76.09% | 70.33% | 75.46% | 69.78% | 76.80% | **136.79 ms** |
| **`MobileNetV2 (TrashNet, fixed split)`** | `TrashNet test` | **78.13%** | **72.09%** | **76.66%** | **71.94%** | **79.15%** | 262.24 ms |
| `MobileNetV2 (TrashNet + RealWaste)` | `TrashNet test` | 74.34% | 65.33% | 66.70% | 64.82% | 73.75% | 254.92 ms |
| `Baseline Custom CNN (original)` | `RealWaste test` | 28.12% | 30.55% | 25.24% | 23.78% | 26.58% | 220.32 ms |
| `MobileNetV2 (original)` | `RealWaste test` | 39.29% | 47.52% | 36.26% | 36.52% | 39.07% | **201.23 ms** |
| `MobileNetV2 (TrashNet, fixed split)` | `RealWaste test` | 44.32% | 50.72% | 40.88% | 41.79% | 44.85% | 259.23 ms |
| **`MobileNetV2 (TrashNet + RealWaste)`** | `RealWaste test` | **81.01%** | **80.67%** | **80.71%** | **80.50%** | **80.96%** | 260.83 ms |

### 1.2 `TrashNet test` (`Data/Test`, `n = 343`) Per-Class Metrics

| Class | Support | Model | Precision | Recall | F1 Score |
|---|---:|---|---:|---:|---:|
| `cardboard` | 51 | `Baseline Custom CNN (original)` | 84.09% | 72.55% | 77.89% |
| `cardboard` | 51 | `MobileNetV2 (original)` | 90.74% | **96.08%** | **93.33%** |
| `cardboard` | 51 | `MobileNetV2 (TrashNet, fixed split)` | **95.83%** | 90.20% | 92.93% |
| `cardboard` | 51 | `MobileNetV2 (TrashNet + RealWaste)` | 65.33% | **96.08%** | 77.78% |
| `glass` | 85 | `Baseline Custom CNN (original)` | 51.43% | 42.35% | 46.45% |
| `glass` | 85 | `MobileNetV2 (original)` | 88.57% | 72.94% | 80.00% |
| `glass` | 85 | `MobileNetV2 (TrashNet, fixed split)` | **90.67%** | 80.00% | **85.00%** |
| `glass` | 85 | `MobileNetV2 (TrashNet + RealWaste)` | 78.26% | **84.71%** | 81.36% |
| `metal` | 50 | `Baseline Custom CNN (original)` | 40.91% | 36.00% | 38.30% |
| `metal` | 50 | `MobileNetV2 (original)` | 64.38% | **94.00%** | 76.42% |
| `metal` | 50 | `MobileNetV2 (TrashNet, fixed split)` | 70.77% | 92.00% | **80.00%** |
| `metal` | 50 | `MobileNetV2 (TrashNet + RealWaste)` | **75.93%** | 82.00% | 78.85% |
| `paper` | 90 | `Baseline Custom CNN (original)` | 56.39% | **83.33%** | 67.26% |
| `paper` | 90 | `MobileNetV2 (original)` | 90.00% | 80.00% | **84.71%** |
| `paper` | 90 | `MobileNetV2 (TrashNet, fixed split)` | 87.95% | 81.11% | 84.39% |
| `paper` | 90 | `MobileNetV2 (TrashNet + RealWaste)` | **91.89%** | 75.56% | 82.93% |
| `plastic` | 58 | `Baseline Custom CNN (original)` | 43.59% | 29.31% | 35.05% |
| `plastic` | 58 | `MobileNetV2 (original)` | **67.57%** | 43.10% | 52.63% |
| `plastic` | 58 | `MobileNetV2 (TrashNet, fixed split)` | 65.91% | **50.00%** | **56.86%** |
| `plastic` | 58 | `MobileNetV2 (TrashNet + RealWaste)` | 63.89% | 39.66% | 48.94% |
| `trash` | 9 | `Baseline Custom CNN (original)` | 0.00% | 0.00% | 0.00% |
| `trash` | 9 | `MobileNetV2 (original)` | 20.69% | **66.67%** | 31.58% |
| `trash` | 9 | `MobileNetV2 (TrashNet, fixed split)` | **21.43%** | **66.67%** | **32.43%** |
| `trash` | 9 | `MobileNetV2 (TrashNet + RealWaste)` | 16.67% | 22.22% | 19.05% |

### 1.3 `RealWaste test` (`Data/RealWaste/test`, `n = 537`) Per-Class Metrics

| Class | Support | Model | Precision | Recall | F1 Score |
|---|---:|---|---:|---:|---:|
| `cardboard` | 69 | `Baseline Custom CNN (original)` | 76.92% | 14.49% | 24.39% |
| `cardboard` | 69 | `MobileNetV2 (original)` | 30.77% | 28.99% | 29.85% |
| `cardboard` | 69 | `MobileNetV2 (TrashNet, fixed split)` | 41.46% | 24.64% | 30.91% |
| `cardboard` | 69 | `MobileNetV2 (TrashNet + RealWaste)` | **82.46%** | **68.12%** | **74.60%** |
| `glass` | 63 | `Baseline Custom CNN (original)` | 14.29% | 22.22% | 17.39% |
| `glass` | 63 | `MobileNetV2 (original)` | 62.96% | 26.98% | 37.78% |
| `glass` | 63 | `MobileNetV2 (TrashNet, fixed split)` | 58.82% | 31.75% | 41.24% |
| `glass` | 63 | `MobileNetV2 (TrashNet + RealWaste)` | **79.10%** | **84.13%** | **81.54%** |
| `metal` | 118 | `Baseline Custom CNN (original)` | 34.93% | 43.22% | 38.64% |
| `metal` | 118 | `MobileNetV2 (original)` | 47.80% | 83.05% | 60.68% |
| `metal` | 118 | `MobileNetV2 (TrashNet, fixed split)` | 53.44% | **85.59%** | 65.80% |
| `metal` | 118 | `MobileNetV2 (TrashNet + RealWaste)` | **84.48%** | 83.05% | **83.76%** |
| `paper` | 75 | `Baseline Custom CNN (original)` | 20.61% | 36.00% | 26.21% |
| `paper` | 75 | `MobileNetV2 (original)` | 50.00% | 24.00% | 32.43% |
| `paper` | 75 | `MobileNetV2 (TrashNet, fixed split)` | 55.32% | 34.67% | 42.62% |
| `paper` | 75 | `MobileNetV2 (TrashNet + RealWaste)` | **81.82%** | **84.00%** | **82.89%** |
| `plastic` | 138 | `Baseline Custom CNN (original)` | 36.57% | 35.51% | 36.03% |
| `plastic` | 138 | `MobileNetV2 (original)` | 80.85% | 27.54% | 41.08% |
| `plastic` | 138 | `MobileNetV2 (TrashNet, fixed split)` | 80.65% | 36.23% | 50.00% |
| `plastic` | 138 | `MobileNetV2 (TrashNet + RealWaste)` | **82.35%** | **81.16%** | **81.75%** |
| `trash` | 74 | `Baseline Custom CNN (original)` | 0.00% | 0.00% | 0.00% |
| `trash` | 74 | `MobileNetV2 (original)` | 12.74% | 27.03% | 17.32% |
| `trash` | 74 | `MobileNetV2 (TrashNet, fixed split)` | 14.63% | 32.43% | 20.17% |
| `trash` | 74 | `MobileNetV2 (TrashNet + RealWaste)` | **73.81%** | **83.78%** | **78.48%** |

---

## 2. Confusion-Matrix Analysis for `mobilenetv2_combined.keras`

### 2.1 `TrashNet test` (`n = 343`, `255 / 343 = 74.34%` correct)

```text
               Predicted:
True \ Pred    cardboard  glass  metal  paper  plastic  trash   Support
cardboard         49        0      0      1       1       0      51
glass              0       72      7      0       6       0      85
metal              0        7     41      0       2       0      50
paper             12        1      2     68       3       4      90
plastic           10       11      4      4      23       6      58
trash              4        1      0      1       1       2       9
Predicted Sum     75       92     54     74      36      12     343
```

Key error patterns on `TrashNet test`:
1. **`cardboard` over-prediction (`75` predicted vs `51` true; `26` false positives):** Although `cardboard` recall is `96.08%` (`49/51`), it absorbs `12` `paper` images (`13.3%` of paper), `10` `plastic` images (`17.2%` of plastic), and `4` `trash` images (`44.4%` of trash), reducing `cardboard` precision from `95.83%` (`TrashNet v2`) to `65.33%`.
2. **`plastic` severe recall drop (`23 / 58 = 39.66%`):** Over `60%` (`35/58`) of TrashNet plastic items are missed — primarily routed into `glass` (`11`, `19.0%`), `cardboard` (`10`, `17.2%`), and `trash` (`6`, `10.3%`). Transparent PET bottles on bright white backgrounds visually overlap with `glass`, while opaque plastic containers/films overlap with RealWaste-learned `cardboard`/`trash` textures.
3. **`trash` miss rate on tiny support (`2 / 9 = 22.22%` recall, `2 / 12 = 16.67%` precision):** `7/9` true TrashNet `trash` items are misclassified (`4` -> `cardboard`, `1` -> `glass`, `1` -> `paper`, `1` -> `plastic`), while `10` non-trash items (`6` `plastic`, `4` `paper`) are falsely predicted as `trash`.
4. **Symmetric `glass <-> metal` boundary:** `7/85` `glass` predicted as `metal`, and `7/50` `metal` predicted as `glass` (clean specular reflections on studio lighting).

### 2.2 `RealWaste test` (`n = 537`, `435 / 537 = 81.01%` correct)

```text
               Predicted:
True \ Pred    cardboard  glass  metal  paper  plastic  trash   Support
cardboard         47        0      3      7       5       7      69
glass              0       53      1      1       7       1      63
metal              0        5     98      0       9       6     118
paper              6        0      1     63       1       4      75
plastic            3        7     10      2     112       4     138
trash              1        2      3      4       2      62      74
Predicted Sum     57       67    116     77     136      84     537
```

Key error patterns on `RealWaste test`:
1. **Elimination of the Trash-Sink Failure Mode:** Unlike `mobilenetv2_best.keras` (`157` predicted as `trash`, `137` false positives) and `mobilenetv2_trashnet_v2.keras` (`164` predicted as `trash`, `140` false positives), `mobilenetv2_combined.keras` keeps `trash` predictions balanced (`84` predicted vs `74` true; `62/74 = 83.78%` recall, `73.81%` precision).
2. **Primary material confusions remain physically plausible:**
   - `plastic` (`112/138 = 81.16%` recall) ↔ `metal` (`98/118 = 83.05%` recall): `10` `plastic` -> `metal` and `9` `metal` -> `plastic` (glossy wrappers, coated cartons/foil-lined containers, metallic sheen).
   - `glass` (`53/63 = 84.13%`) ↔ `plastic`: `7` `glass` -> `plastic` and `7` `plastic` -> `glass`.
   - `cardboard` (`47/69 = 68.12%`) ↔ `paper`/`trash`: `7` `cardboard` -> `paper` (plus `6` `paper` -> `cardboard`) and `7` `cardboard` -> `trash`, along with `5` `cardboard` -> `plastic`.
   - `trash` false positives (`22` total): `7` from `cardboard`, `6` from `metal`, `4` from `paper`, `4` from `plastic`, `1` from `glass`.

---

## 3. Validation-Selected Thresholds, Coverage, and Accepted Accuracy (All 3 MobileNetV2 Checkpoints)

Selection rule in [src/common.py](file:///C:/smart-waste-segregation/Smart-Garbage-Segregation/src/common.py): `lowest threshold with val accepted_accuracy >= 85% and coverage >= 50%`.

### 3.1 Calibration Summary Across All Three MobileNetV2 Models

| Checkpoint | History JSON & Validation Split | Val Selected Threshold | Validation Coverage / Accepted Acc / Flagged Acc | App Runtime Behavior (`Deployment/app.py`) |
|---|---|---:|---|---|
| `MobileNetV2 (original)` (`mobilenetv2_best.keras`) | [training_history_mobilenetv2.json](file:///C:/smart-waste-segregation/Smart-Garbage-Segregation/results/training_history_mobilenetv2.json) *(faulty unstratified validation: `plastic`+`trash` only; no `selected_threshold`)* | **None** (`load_validation_threshold("mobilenetv2_best")` → `(None, None)`) | N/A (uncalibrated) | Falls back to `FALLBACK_THRESHOLD = 0.60`, captioned **Uncalibrated fallback (60%)** |
| `MobileNetV2 (TrashNet, fixed split)` (`mobilenetv2_trashnet_v2.keras`) | [training_history_mobilenetv2_trashnet_v2.json](file:///C:/smart-waste-segregation/Smart-Garbage-Segregation/results/training_history_mobilenetv2_trashnet_v2.json) *(`n = 437`, 6 classes)* | **`0.50`** | **`96.34%`** / **`87.17%`** / `31.25%` | Slider defaults to **`0.50`**, captioned **Validation-selected (50%) — val accepted accuracy: 87.2%, coverage: 96.3%** |
| `MobileNetV2 (TrashNet + RealWaste)` (`mobilenetv2_combined.keras`) | [training_history_mobilenetv2_combined.json](file:///C:/smart-waste-segregation/Smart-Garbage-Segregation/results/training_history_mobilenetv2_combined.json) *(`n = 974`, 6 classes)* | **`0.50`** | **`93.22%`** / **`85.79%`** / `50.00%` | Slider defaults to **`0.50`**, captioned **Validation-selected (50%) — val accepted accuracy: 85.8%, coverage: 93.2%** |

### 3.2 Complete Validation Sweeps (`mobilenetv2_trashnet_v2` & `mobilenetv2_combined`)

| Threshold | `TrashNet v2` Val Cov / Acc / Flagged Acc | `Combined` Val Cov / Acc / Flagged Acc |
|---:|---|---|
| **`0.50*`** | **`96.34%` / `87.17%` / `31.25%`** | **`93.22%` / `85.79%` / `50.00%`** |
| `0.55` | `94.28%` / `88.11%` / `36.00%` | `89.63%` / `86.60%` / `55.45%` |
| `0.60` | `89.93%` / `88.55%` / `54.55%` | `86.65%` / `87.56%` / `56.15%` |
| `0.65` | `87.19%` / `89.24%` / `57.14%` | `83.47%` / `88.56%` / `57.14%` |
| `0.70` | `82.15%` / `90.53%` / `60.26%` | `79.77%` / `89.19%` / `60.41%` |
| `0.75` | `78.49%` / `91.25%` / `62.77%` | `73.61%` / `91.21%` / `61.48%` |
| `0.80` | `72.77%` / `92.77%` / `64.71%` | `69.20%` / `92.88%` / `62.00%` |
| `0.85` | `69.11%` / `93.38%` / `66.67%` | `64.99%` / `93.84%` / `63.93%` |
| `0.90` | `59.95%` / `93.89%` / `72.00%` | `58.62%` / `95.62%` / `66.00%` |

### 3.3 Held-Out Test Performance Under Validation (`0.50`) vs App Fallback (`0.60`) & Higher Thresholds

| Model | Operating Point | `TrashNet test` Cov / Acc (Flagged Acc) | `RealWaste test` Cov / Acc (Flagged Acc) |
|---|---:|---|---|
| `MobileNetV2 (original)` | `0.50` | `92.42%` / `78.86%` (`42.31%`) | `83.61%` / `42.54%` (`22.73%`) |
| `MobileNetV2 (original)` | **`0.60` (app fallback)** | `83.97%` / `80.90%` (`50.91%`) | `71.51%` / `44.79%` (`25.49%`) |
| `MobileNetV2 (original)` | `0.75` | `71.72%` / `86.59%` (`49.48%`) | `51.02%` / `49.64%` (`28.52%`) |
| `MobileNetV2 (original)` | `0.90` | `50.44%` / `91.91%` (`60.00%`) | `31.10%` / `54.49%` (`32.43%`) |
| `MobileNetV2 (TrashNet, fixed split)` | **`0.50` (val selected)** | **`96.50%` / `78.55%`** (`66.67%`) | **`88.45%` / `45.89%`** (`32.26%`) |
| `MobileNetV2 (TrashNet, fixed split)` | `0.60` | `88.63%` / `81.58%` (`51.28%`) | `78.58%` / `47.16%` (`33.91%`) |
| `MobileNetV2 (TrashNet, fixed split)` | `0.75` | `75.51%` / `85.71%` (`54.76%`) | `58.85%` / `51.27%` (`34.39%`) |
| `MobileNetV2 (TrashNet, fixed split)` | `0.90` | `57.14%` / `88.78%` (`63.95%`) | `37.80%` / `54.68%` (`38.02%`) |
| `MobileNetV2 (TrashNet + RealWaste)` | **`0.50` (val selected)** | **`93.00%` / `78.37%`** (`20.83%`) | **`93.30%` / `83.83%`** (`41.67%`) |
| `MobileNetV2 (TrashNet + RealWaste)` | `0.60` | `85.13%` / `83.56%` (`21.57%`) | `85.10%` / **`86.87%`** (`47.50%`) |
| `MobileNetV2 (TrashNet + RealWaste)` | `0.75` | `72.30%` / **`88.31%`** (`37.89%`) | `71.88%` / **`93.26%`** (`49.67%`) |
| `MobileNetV2 (TrashNet + RealWaste)` | `0.90` | `52.19%` / **`94.97%`** (`51.83%`) | `58.10%` / **`94.87%`** (`61.78%`) |

**Key Observation:** Because the selection rule picks the *lowest* threshold meeting `>= 85%` validation accepted accuracy, both retrained models default to `0.50`. On held-out test sets, `mobilenetv2_combined.keras` at `0.50` drops slightly below `85%` (`83.83%` on `RealWaste test`, `78.37%` on `TrashNet test`), whereas `0.60` (`86.87%` at `85.10%` coverage on RealWaste, `83.56%` on TrashNet) or `0.65` (`88.07%` on RealWaste, `85.36%` on TrashNet at `~81%` coverage) exceeds `85%` accepted accuracy on real-world and/or both benchmarks.

---

## 4. Classes Where `mobilenetv2_combined.keras` Performs Poorly

1. **Severe Weakness — `trash` on `TrashNet test` (`F1 = 19.05%`, Precision `16.67%`, Recall `22.22%`, `n = 9`):**
   - Only `2/9` studio TrashNet `trash` items are recognized (`4` become `cardboard`, `1` each `glass`, `paper`, `plastic`), while `10` FPs (`6` `plastic`, `4` `paper`) make precision `2/12 = 16.67%`.
   - Causes: tiny test sample size (`n = 9`), lower `trash` class weight in combined training (`1.5809` vs `2.8529` in TrashNet-only), and visual shift between TrashNet's heterogeneous studio `trash` and RealWaste's `Miscellaneous Trash` (`78.48%` F1 on RealWaste).
2. **Poor Recall — `plastic` on `TrashNet test` (`F1 = 48.94%`, Recall `39.66%`, Precision `63.89%`, `n = 58`):**
   - Misses `35/58` studio plastic samples (`11` -> `glass`, `10` -> `cardboard`, `6` -> `trash`, `4` -> `metal`, `4` -> `paper`). Noticeably lower than `RealWaste test` `plastic` (`81.75%` F1, `81.16%` recall) and combined validation `plastic` (`80.58%` F1, `75.34%` recall), indicating clean white-background TrashNet plastic objects suffer under cross-domain feature sharing.
3. **Low Precision — `cardboard` on `TrashNet test` (`Precision = 65.33%`, Recall `96.08%`, `F1 = 77.78%`, `n = 51`):**
   - High recall (`49/51`) is paired with `26` false positives (`12` `paper`, `10` `plastic`, `4` `trash`).
4. **Moderate Weak Spots on `RealWaste test` (no severe failures; range is `74.60%–83.76%` F1):**
   - **`cardboard` recall (`68.12%`, `47/69`, `F1 = 74.60%`):** Lowest `RealWaste` F1 — `22/69` field cardboard items split across `paper` (`7`), `trash` (`7`), `plastic` (`5`), and `metal` (`3`).
   - **`trash` precision (`73.81%`, `62/84`, `F1 = 78.48%`):** Lowest `RealWaste` precision (`22` non-trash items across `cardboard`, `metal`, `paper`, `plastic`, `glass` predicted as `trash`).
5. **Closed-Set Blind Spots (Architectural Limit):** Excluded RealWaste categories — `Food Organics` (`411`), `Textile Trash` (`318`), `Vegetation` (`436`) — plus wet/sanitary/special-care waste under SWM Rules 2026 cannot be rejected as out-of-distribution except via low softmax confidence.

---

## 5. Explanation of the 3 `pytest` Warnings and Impact on Correctness

During the full verification run (`C:\Program Files\Python312\python.exe -m pytest tests test_baseline_smoke.py -v`), all **30/30 tests passed** (`0` failed, `0` skipped) with **3 warnings** from:
- `test_baseline_smoke.py::test_model_loading_and_architecture`
- `test_baseline_smoke.py::test_inference_probability_distribution`
- `test_baseline_smoke.py::test_sample_image_inference`

**Exact Warning Text:**
```text
keras\src\layers\convolutional\base_conv.py:113: UserWarning: Do not pass an `input_shape`/`input_dim` argument to a layer. When using Sequential models, prefer using an `Input(shape)` object as the first layer in the model instead.
```

**Root Cause:**  
In [Deployment/utils.py](file:///C:/smart-waste-segregation/Smart-Garbage-Segregation/Deployment/utils.py#L63-L64), `model_arc()` builds the legacy Baseline Custom CNN `Sequential` model with `Conv2D(32, kernel_size=(3, 3), padding='same', input_shape=(300, 300, 3), activation='relu')` instead of placing `tf.keras.Input(shape=(300, 300, 3))` first. Keras 3 emits this style/deprecation `UserWarning` every time `load_baseline_model()` instantiates `model_arc()` (the same warning also appeared in `.venv` running `test_baseline_smoke.py`).

**Does it affect correctness?**  
**No.**
- Keras 3 still constructs the exact `(None, 300, 300, 3)` input signature, `(None, 6)` softmax output, and `2,843,910` parameter structure required to load `weights/modelnew.h5` (`model.load_weights(...)`).
- All smoke assertions (shape, probability sum `= 1.0`, `visualize/plastic25.jpg` classified as `plastic` with confidence `> 0.90`) pass cleanly.
- Neither `mobilenetv2_best.keras`, `mobilenetv2_trashnet_v2.keras`, nor `mobilenetv2_combined.keras` executes `model_arc()`. Leaving `Deployment/utils.py` unchanged avoids risking any layer-graph mismatch against legacy `.h5` weights.

---

## 6. Confirmation That `mobilenetv2_combined.keras` Works Through the Actual App Inference Pipeline

Verified directly in `.venv` (`C:\smart-waste-segregation\.venv\Scripts\python.exe`) with isolated temporary SQLite storage (`WASTE_HISTORY_DB` in a temporary directory, leaving the repository clean):

1. **Model Discovery & Metadata ([Deployment/inference.py](file:///C:/smart-waste-segregation/Smart-Garbage-Segregation/Deployment/inference.py)):**
   - `discover_models(MODELS_DIR, weights_dir=WEIGHTS_DIR)` discovers `mobilenetv2_combined` at index `2`: key `mobilenetv2_combined`, display name `MobileNetV2 (TrashNet + RealWaste)`, file `mobilenetv2_combined.keras`, `model_type="mobilenet"`.
   - `load_validation_threshold("mobilenetv2_combined", RESULTS_DIR)` reads [training_history_mobilenetv2_combined.json](file:///C:/smart-waste-segregation/Smart-Garbage-Segregation/results/training_history_mobilenetv2_combined.json) and returns threshold `0.50` (`coverage=0.9322`, `accepted_accuracy=0.8579`).
2. **End-to-End Inference, Disposal Guidance & SQLite History ([Deployment/app.py](file:///C:/smart-waste-segregation/Smart-Garbage-Segregation/Deployment/app.py), [Deployment/disposal.py](file:///C:/smart-waste-segregation/Smart-Garbage-Segregation/Deployment/disposal.py), [Deployment/history.py](file:///C:/smart-waste-segregation/Smart-Garbage-Segregation/Deployment/history.py)):**
   - Loaded checkpoint via `app.load_model_by_type(path, "mobilenet")` -> `open_image(bytes)` -> `preprocess_mobilenet(img)` -> `model.predict(batch)` -> `disposal.get_guidance(label)` -> `history.add_prediction(...)`:
     - `Data/Test/cardboard/cardboard353.jpg` → `paper`, confidence `0.7484`, probability sum `1.000000`, `below_thresh=False`, stream `Dry waste (recyclable)`.
     - `Data/RealWaste/test/trash/Miscellaneous Trash_10.jpg` → `trash`, confidence `0.6269`, probability sum `1.000000`, `below_thresh=False`, stream `Check manually: mixed / non-recyclable (or uncertain) waste`.
   - Isolated SQLite database logged both rows cleanly (`threshold=0.5`, `model_name="MobileNetV2 (TrashNet + RealWaste)"`).
3. **Interactive UI State & Dashboard (`AppTest` on [Deployment/app.py](file:///C:/smart-waste-segregation/Smart-Garbage-Segregation/Deployment/app.py)):**
   - Selecting index `2` (`MobileNetV2 (TrashNet + RealWaste)`) in `AppTest` succeeded with zero exceptions, updating the sidebar slider to `0.5` and caption to `Checkpoint: mobilenetv2_combined.keras` and `Threshold source: Validation-selected (50%) — val accepted accuracy: 85.8%, coverage: 93.2%`.
   - Switching to `Dashboard` rendered `Model comparison` cleanly without exception (`3` dataframes for summary table, confusion matrix, and confidence threshold table; plus per-class F1, Recall, and Precision charts covering all 4 models and both test sets).

---

## 7. Confirmation That the App's Default Model Remains Unchanged

1. **Code Order ([Deployment/inference.py](file:///C:/smart-waste-segregation/Smart-Garbage-Segregation/Deployment/inference.py#L23-L27)) & UI Selection ([Deployment/app.py](file:///C:/smart-waste-segregation/Smart-Garbage-Segregation/Deployment/app.py#L132-L138)):**  
   `MODEL_CANDIDATES[0]` is `("mobilenetv2_best", "mobilenetv2_best.keras", "MobileNetV2 (original)", "mobilenet")` and `st.sidebar.selectbox(..., index=0)` defaults to index `0`.
2. **`find_model(MODELS_DIR)` Check:** Returns `(C:\smart-waste-segregation\Smart-Garbage-Segregation\models\mobilenetv2_best.keras, 'MobileNetV2 (original)')`.
3. **Live `AppTest` Verification:** Confirmed `selectbox.value == 0` (`MobileNetV2 (original)`), slider value `0.6`, caption `Checkpoint: mobilenetv2_best.keras` and `Threshold source: Uncalibrated fallback (60%) — not selected using validation data (no clean validation calibration exists for this checkpoint)`.
4. **Checkpoint Integrity Preserved:**  
   - `models/mobilenetv2_best.keras` SHA-256 `46d4a056d90c31b038424b3d414f66328f96d760dec7ee8b064012e407e63a3f` (unchanged since `2026-10-12 17:59:13`).  
   - `weights/modelnew.h5` SHA-256 `2b15bc27c370c2a6c38a8c69b60a22eea4d8a86b3b2df28f797db9a3e64ffcae` (unchanged since `2026-10-12 17:23:11`).

---

## 8. Final Deployment Recommendation, Evidence, and Limitations

### Recommendation: **Approve & Promote `mobilenetv2_combined.keras` as the New Deployment Default (With Explicit Selection Retained for `mobilenetv2_trashnet_v2.keras` & `mobilenetv2_best.keras`)**

For a **Smart Waste Segregation Assistant** serving real-world uploads, webcam photos, and web links rather than sterile white-background studio cutouts, **`mobilenetv2_combined.keras` (`MobileNetV2 (TrashNet + RealWaste)`) is the clear deployment candidate**:

1. **Evidence for Promoting `mobilenetv2_combined.keras`:**
   - **Massive real-world gain:** On `RealWaste test` (`n = 537`), accuracy jumps from **39.29%** (`MobileNetV2 (original)`) and **44.32%** (`MobileNetV2 (TrashNet, fixed split)`) to **81.01%** (`+41.72` / `+36.69` percentage points), with macro F1 rising from **36.52%** / **41.79%** to **80.50%**.
   - **Eliminates dangerous `trash` collapse:** Both TrashNet-only MobileNetV2 models dump `38–40` cardboard, `37–39` paper, and `36–38` plastic real-world images into `trash` (`12.74%–14.63%` `trash` precision on `RealWaste test`), whereas `mobilenetv2_combined.keras` achieves balanced `73.81%` precision / `83.78%` recall on `trash` (`78.48%` F1) and `>= 74.6%` F1 across every RealWaste class.
   - **Actionable confidence filtering:** At `t = 0.60`, `mobilenetv2_combined.keras` achieves `86.87%` accepted accuracy on `RealWaste test` (`85.10%` coverage) and `83.56%` on `TrashNet test` (`85.13%` coverage); at `t = 0.75`, accepted accuracy reaches `93.26%` (`RealWaste`) and `88.31%` (`TrashNet`), compared to only `49.64%` / `51.27%` for the TrashNet-only MobileNetV2 models on `RealWaste`.
   - **Acceptable studio accuracy & compact artifact:** Retains `74.34%` overall accuracy on `TrashNet test` (`22.62 MB`, `~255–261 ms` median CPU latency), only `-1.75` points behind `mobilenetv2_best.keras` (`76.09%`) despite vastly stronger out-of-lab robustness.
2. **Why Not Default to `mobilenetv2_trashnet_v2.keras`:**
   - While `mobilenetv2_trashnet_v2.keras` achieves the highest `TrashNet test` score (**78.13% accuracy / 71.94% macro F1**), its `44.32%` `RealWaste test` accuracy confirms that TrashNet-only training still fails badly under real-world cluttered backgrounds and deformed waste. Keep it available at index `1` as the clean studio benchmark / fallback option.
3. **Key Limitations & Pre-Promotion Conditions to Note:**
   - **Studio `plastic` & `trash` regression on TrashNet:** `mobilenetv2_combined.keras` drops on studio TrashNet `plastic` (`39.66%` recall, `48.94%` F1) and tiny-support `trash` (`22.22%` recall, `19.05%` F1, `n = 9`), alongside lower `cardboard` precision (`65.33%`).
   - **Confidence Threshold Calibration Note (`0.50` vs `0.60`):** Validation calibration selects `0.50` (`85.79%` accepted val acc), where held-out test accepted accuracy is slightly lower (`83.83%` RealWaste, `78.37%` TrashNet). Stakeholders may wish to either keep validation-selected `0.50` as documented or set a slightly higher `>= 0.60` threshold policy (`min_threshold=0.60` in calibration / guidance) during UI promotion for higher precision (`86.87%` RealWaste accepted accuracy).
   - **Closed-Set 6-Class Assumption:** Real-world streams containing `Food Organics`, `Textile Trash`, `Vegetation`, sanitary waste, e-waste, batteries, or medical waste are never labeled separately and still receive one of the six classes (requiring manual user verification per [Deployment/disposal.py](file:///C:/smart-waste-segregation/Smart-Garbage-Segregation/Deployment/disposal.py)).
   - **License Constraint:** RealWaste images carry **CC BY-NC-SA 4.0** per `sam-single/realwaste`, restricting `mobilenetv2_combined.keras` to **non-commercial academic/research use**.
   - **Git Tracking Decision:** Both `models/mobilenetv2_trashnet_v2.keras` and `models/mobilenetv2_combined.keras` (`22.62 MB` each) are currently untracked; confirm how `.keras` binaries should be tracked before committing on `feature/realwaste-integration`.
