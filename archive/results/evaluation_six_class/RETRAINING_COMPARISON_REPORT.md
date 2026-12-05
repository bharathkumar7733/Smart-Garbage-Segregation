# Retraining & 4-Model Evaluation Comparison Report

**Branch:** `feature/realwaste-integration`  
**Repository:** [Smart-Garbage-Segregation](file:///C:/smart-waste-segregation/Smart-Garbage-Segregation)  
**Evaluation Timestamp:** `2026-11-30T20:52:22+05:30`  
**Evaluation Script:** [src/evaluate_models.py](file:///C:/smart-waste-segregation/Smart-Garbage-Segregation/src/evaluate_models.py)  
**Training Script:** [src/train_mobilenet.py](file:///C:/smart-waste-segregation/Smart-Garbage-Segregation/src/train_mobilenet.py)

---

## 1. Executive Summary

Both approved retraining experiments (**Experiment A: TrashNet-only `mobilenetv2_trashnet_v2.keras`** and **Experiment B: Combined TrashNet + RealWaste `mobilenetv2_combined.keras`**) completed cleanly under identical architecture, augmentation, optimizer, learning-rate schedule, batch size, and random seed (`42`), with zero test-set contamination and all existing checkpoints, historical reports, and test sets preserved untouched.

Key outcomes across the two separate, untouched test benchmarks (`Data/Test`, `n = 343`; `Data/RealWaste/test`, `n = 537`):

1. **Fixing the split and data curation improved same-domain AND cross-domain accuracy (`Experiment A` vs `MobileNetV2 (original)`):**  
   Replacing the unstratified `validation_split=0.2` (which previously placed only `plastic` and `trash` in validation) with curated, perceptual-cluster-grouped `StratifiedGroupKFold` (`n_splits=5`, `seed=42`) raised `TrashNet test` accuracy from **76.09% → 78.13%** (`+2.04%`, macro F1 **69.78% → 71.94%**) and simultaneously raised `RealWaste test` accuracy from **39.29% → 44.32%** (`+5.03%`, macro F1 **36.52% → 41.79%**) without adding any RealWaste training images.
2. **Adding RealWaste training data closed the real-world domain gap (`Experiment B` vs `MobileNetV2 (original)` & `Experiment A`):**  
   `MobileNetV2 (TrashNet + RealWaste)` achieved **81.01% accuracy** and **80.50% macro F1** on `RealWaste test` — a **+41.72 percentage point** accuracy gain over `MobileNetV2 (original)` (**39.29%**) and **+36.69 percentage points** over `MobileNetV2 (TrashNet, fixed split)` (**44.32%**). Per-class `RealWaste` F1 improved substantially across all six categories, most dramatically in `trash` (`17.32% → 78.48%`), `paper` (`32.43% → 82.89%`), `cardboard` (`29.85% → 74.60%`), `glass` (`37.78% → 81.54%`), and `plastic` (`41.08% → 81.75%`).
3. **Domain Trade-off on Studio TrashNet Images:**  
   `MobileNetV2 (TrashNet + RealWaste)` traded **-3.79%** accuracy (**78.13% → 74.34%**) and **-7.12%** macro F1 (**71.94% → 64.82%**) on `TrashNet test` relative to `MobileNetV2 (TrashNet, fixed split)`, largely driven by lower recall on TrashNet's small `trash` test subset (`2/9 = 22.22%` recall) and higher cardboard false positives (`cardboard` precision `65.33%`) as the `trash` class weight dropped from `2.8529` to `1.5809` under combined domain balancing.
4. **Production Deployment State Unchanged:**  
   No automatic promotion was performed. Per [Deployment/inference.py](file:///C:/smart-waste-segregation/Smart-Garbage-Segregation/Deployment/inference.py), `MobileNetV2 (original)` (`models/mobilenetv2_best.keras`) remains at index `0` as the default model in [Deployment/app.py](file:///C:/smart-waste-segregation/Smart-Garbage-Segregation/Deployment/app.py), while the two new checkpoints remain explicitly selectable in the UI dropdown pending stakeholder model-selection sign-off.

---

## 2. Experimental Controls & Integrity Verification

### 2.1 Preserved Assets & Untouched Test Sets

| Asset | Pre-Experiment Verification | Post-Experiment Verification | Status |
|---|---|---|---|
| `Data/Test` (`343` files) | `2de5dd907fa20d372676e818cbf5738db7180b8411289d4bd8b3244f92d6f887` ([REALWASTE_BASELINE_REPORT.md](file:///C:/smart-waste-segregation/Smart-Garbage-Segregation/REALWASTE_BASELINE_REPORT.md)) | `2de5dd907fa20d372676e818cbf5738db7180b8411289d4bd8b3244f92d6f887`, max `LastWriteTime` `2026-10-12 17:23:08` | Byte-for-byte untouched |
| `Data/RealWaste/test` (`537` files) | Generated at RealWaste prep (`2026-11-30 15:15:01`, `prep_report.json`) | `5327b401f31cc6baaab9da92b50a140196bd3dae4533b0e92986cbb916717686`, max `LastWriteTime` `2026-11-30 15:15:01` | Untouched |
| [models/mobilenetv2_best.keras](file:///C:/smart-waste-segregation/Smart-Garbage-Segregation/models/mobilenetv2_best.keras) | `46d4a056d90c31b038424b3d414f66328f96d760dec7ee8b064012e407e63a3f` ([audit_metrics.json](file:///C:/smart-waste-segregation/Smart-Garbage-Segregation/results/verification/audit_metrics.json)) | `46d4a056d90c31b038424b3d414f66328f96d760dec7ee8b064012e407e63a3f`, `LastWriteTime` `2026-10-12 17:59:13` | Byte-for-byte untouched |
| [weights/modelnew.h5](file:///C:/smart-waste-segregation/Smart-Garbage-Segregation/weights/modelnew.h5) | `2b15bc27c370c2a6c38a8c69b60a22eea4d8a86b3b2df28f797db9a3e64ffcae` ([audit_metrics.json](file:///C:/smart-waste-segregation/Smart-Garbage-Segregation/results/verification/audit_metrics.json)) | `2b15bc27c370c2a6c38a8c69b60a22eea4d8a86b3b2df28f797db9a3e64ffcae`, `LastWriteTime` `2026-10-12 17:23:11` | Byte-for-byte untouched |
| Historical results (`results/baseline/`, `results/model_comparison/`, `results/verification/`, `training_history_mobilenetv2.json`) | Committed / pre-existing | Clean in `git status`; `training_history_mobilenetv2.json` `LastWriteTime` `2026-10-12 18:01:24` | Preserved untouched |

### 2.2 Architecture, Hyperparameters & Split Controls

Both retraining runs used the exact same code path in [src/train_mobilenet.py](file:///C:/smart-waste-segregation/Smart-Garbage-Segregation/src/train_mobilenet.py) and [src/common.py](file:///C:/smart-waste-segregation/Smart-Garbage-Segregation/src/common.py):

- **Labels Order:** `["cardboard", "glass", "metal", "paper", "plastic", "trash"]`
- **Random Seeds:** `42` (`random`, `numpy`, `tensorflow`, and `StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)`)
- **Input & Augmentation:** `224 x 224` RGB (`ImageOps.exif_transpose` + LANCZOS resize), `batch_size = 32`; `RandomFlip("horizontal")`, `RandomRotation(0.15)`, `RandomZoom(0.15)`, `RandomTranslation(0.1, 0.1)`, internal `Rescaling(1/127.5, offset=-1.0)`
- **Backbone & Head:** ImageNet `MobileNetV2` (`154` layers, `include_top=False`) → `GlobalAveragePooling2D` → `Dropout(0.3)` → `Dense(128, relu)` → `Dropout(0.2)` → `Dense(6, softmax)` (`2,422,726` total parameters)
- **Stage 1 (Head):** Backbone frozen, `Adam(lr=1e-3)`, `sparse_categorical_crossentropy`, `12` epochs, `ReduceLROnPlateau(factor=0.5, patience=2, min_lr=1e-5)`, `EarlyStopping(monitor="val_loss", patience=4, restore_best_weights=True)`
- **Stage 2 (Fine-tuning):** Top `30` backbone layers (`124..153`, with all `BatchNormalization` layers kept frozen), `Adam(lr=1e-5)`, `8` epochs, `ReduceLROnPlateau(factor=0.5, patience=2, min_lr=1e-7)`, `EarlyStopping(monitor="val_loss", patience=4, restore_best_weights=True)`, `ModelCheckpoint` seeded with `initial_value_threshold=min(stage1.val_loss)`
- **Curation & Leakage Isolation:**
  - Approved exclusions from [Data/curation_manifest.json](file:///C:/smart-waste-segregation/Smart-Garbage-Segregation/Data/curation_manifest.json): `Data/Train/metal/metal91.jpg`, `Data/Train/glass/glass176.jpg`, and `Data/Train/plastic/plastic332.jpg` excluded in-memory from training/validation while preserving original disk files (`glass115.jpg`, `plastic152.jpg`, `glass389.jpg` retained).
  - TrashNet perceptual near-duplicate groups (`13` clusters) kept intact within single splits; RealWaste intra-dataset near-duplicate clusters (`3` clusters) kept intact within RealWaste `train`.
  - Split overlap audit: `path_overlap_count = 0`, `md5_overlap_count = 0`, and zero RealWaste test paths included in training or validation.

### 2.3 Training Runs, Timings, Class Counts & Weights

| Parameter | Experiment A (`--data trashnet`) | Experiment B (`--data combined`) |
|---|---|---|
| Checkpoint File | [models/mobilenetv2_trashnet_v2.keras](file:///C:/smart-waste-segregation/Smart-Garbage-Segregation/models/mobilenetv2_trashnet_v2.keras) | [models/mobilenetv2_combined.keras](file:///C:/smart-waste-segregation/Smart-Garbage-Segregation/models/mobilenetv2_combined.keras) |
| Checkpoint Size / SHA-256 | `22.62 MB` / `180c433b1a24c0b68a675931b088381888ad7b5449edba3b559b11ef6f8cd4ba` | `22.62 MB` / `4db3b5b80c55d53db607f19d0bd37cf941e1d345d70fcbda93c5b268d7fe4667` |
| History JSON | [results/training_history_mobilenetv2_trashnet_v2.json](file:///C:/smart-waste-segregation/Smart-Garbage-Segregation/results/training_history_mobilenetv2_trashnet_v2.json) | [results/training_history_mobilenetv2_combined.json](file:///C:/smart-waste-segregation/Smart-Garbage-Segregation/results/training_history_mobilenetv2_combined.json) |
| Training Log | [results/evaluation/train_trashnet_v2.log](file:///C:/smart-waste-segregation/Smart-Garbage-Segregation/results/evaluation/train_trashnet_v2.log) | [results/evaluation/train_combined.log](file:///C:/smart-waste-segregation/Smart-Garbage-Segregation/results/evaluation/train_combined.log) |
| Started → Completed | `2026-11-30T16:51:37` → `17:26:57` | `2026-11-30T17:32:00` → `20:46:21` |
| Duration (Stage 1 / Stage 2 / Total) | `730.67s` / `1389.59s` / **`2120.25s`** (`~35.3 min`) | `9224.33s` / `2436.39s` / **`11660.71s`** (`~3h 14m`) |
| Epochs & Best Checkpoint Epoch | Stage 1: `12` (best `8`) • Stage 2: `8` (**best `5`**, `val_loss=0.4579`) | Stage 1: `12` (best `10`) • Stage 2: `8` (**best `8`**, `val_loss=0.5113`) |
| Train / Validation Samples | **`1,746` / `437`** (TrashNet only) | **`4,259` / `974`** (`1,746+2,513` train / `437+537` val) |
| Validation Accuracy / Macro F1 | **85.13%** / **85.06%** | **83.37%** / **83.13%** |
| Validation Selected Threshold | **`0.50`** (`96.34%` coverage, `87.17%` accepted acc) | **`0.50`** (`93.22%` coverage, `85.79%` accepted acc) |

#### Per-Class Training / Validation Counts and Balanced Class Weights

| Class | Exp A Train | Exp A Val | Exp A Class Weight | Exp B Train | Exp B Val | Exp B Class Weight |
|---|---:|---:|---:|---:|---:|---:|
| `cardboard` | 282 | 70 | 1.0319 | 605 | 139 | 1.1733 |
| `glass` | 332 | 83 | 0.8765 | 626 | 146 | 1.1339 |
| `metal` | 287 | 72 | 1.0139 | 841 | 190 | 0.8440 |
| `paper` | 403 | 101 | 0.7221 | 753 | 176 | 0.9427 |
| `plastic` | 340 | 85 | 0.8559 | 985 | 223 | 0.7206 |
| `trash` | 102 | 26 | 2.8529 | 449 | 100 | 1.5809 |
| **Total** | **1,746** | **437** | — | **4,259** | **974** | — |

---

## 3. Validation Metrics & Threshold Calibration (Pre-Test, Validation-Only)

Thresholds are calibrated exclusively on each model's validation split using the rule:  
`lowest threshold with val accepted_accuracy >= 85% and coverage >= 50%`.

| Threshold | Exp A Coverage | Exp A Accepted Acc | Exp A Flagged Acc | Exp B Coverage | Exp B Accepted Acc | Exp B Flagged Acc |
|---:|---:|---:|---:|---:|---:|---:|
| **0.50\*** | **96.34%** | **87.17%** | 31.25% | **93.22%** | **85.79%** | 50.00% |
| 0.55 | 94.28% | 88.11% | 36.00% | 89.63% | 86.60% | 55.45% |
| 0.60 | 89.93% | 88.55% | 54.55% | 86.65% | 87.56% | 56.15% |
| 0.65 | 87.19% | 89.24% | 57.14% | 83.47% | 88.56% | 57.14% |
| 0.70 | 82.15% | 90.53% | 60.26% | 79.77% | 89.19% | 60.41% |
| 0.75 | 78.49% | 91.25% | 62.77% | 73.61% | 91.21% | 61.48% |
| 0.80 | 72.77% | 92.77% | 64.71% | 69.20% | 92.88% | 62.00% |
| 0.85 | 69.11% | 93.38% | 66.67% | 64.99% | 93.84% | 63.93% |
| 0.90 | 59.95% | 93.89% | 72.00% | 58.62% | 95.62% | 66.00% |

\*Selected threshold (`0.50`) for both `mobilenetv2_trashnet_v2` and `mobilenetv2_combined`.  
Note: `mobilenetv2_best.keras` (`MobileNetV2 (original)`) and `weights/modelnew.h5` lack clean 6-class validation calibration history and therefore keep the `0.60` uncalibrated UI fallback in [Deployment/app.py](file:///C:/smart-waste-segregation/Smart-Garbage-Segregation/Deployment/app.py).

---

## 4. Independent Test Set Comparison (All 4 Models)

All four models were evaluated independently via [src/evaluate_models.py](file:///C:/smart-waste-segregation/Smart-Garbage-Segregation/src/evaluate_models.py), outputting [metrics.json](file:///C:/smart-waste-segregation/Smart-Garbage-Segregation/results/evaluation/metrics.json) and [summary.csv](file:///C:/smart-waste-segregation/Smart-Garbage-Segregation/results/evaluation/summary.csv).

### 4.1 `TrashNet test` (`Data/Test`, `n = 343`)

| Model | Accuracy | Macro Precision | Macro Recall | Macro F1 | Weighted F1 | Median Latency | File Size |
|---|---:|---:|---:|---:|---:|---:|---:|
| `Baseline Custom CNN (original)` (`modelnew.h5`) | 53.35% | 46.07% | 43.92% | 44.16% | 52.25% | 224.21 ms | 32.60 MB |
| `MobileNetV2 (original)` (`mobilenetv2_best.keras`) | 76.09% | 70.33% | 75.46% | 69.78% | 76.80% | **136.79 ms** | 22.62 MB |
| **`MobileNetV2 (TrashNet, fixed split)`** *(Exp A)* | **78.13%** | **72.09%** | **76.66%** | **71.94%** | **79.15%** | 262.24 ms | 22.62 MB |
| `MobileNetV2 (TrashNet + RealWaste)` *(Exp B)* | 74.34% | 65.33% | 66.70% | 64.82% | 73.75% | 254.92 ms | 22.62 MB |

### 4.2 `RealWaste test` (`Data/RealWaste/test`, `n = 537`)

| Model | Accuracy | Macro Precision | Macro Recall | Macro F1 | Weighted F1 | Median Latency | File Size |
|---|---:|---:|---:|---:|---:|---:|---:|
| `Baseline Custom CNN (original)` (`modelnew.h5`) | 28.12% | 30.55% | 25.24% | 23.78% | 26.58% | 220.32 ms | 32.60 MB |
| `MobileNetV2 (original)` (`mobilenetv2_best.keras`) | 39.29% | 47.52% | 36.26% | 36.52% | 39.07% | **201.23 ms** | 22.62 MB |
| `MobileNetV2 (TrashNet, fixed split)` *(Exp A)* | 44.32% | 50.72% | 40.88% | 41.79% | 44.85% | 259.23 ms | 22.62 MB |
| **`MobileNetV2 (TrashNet + RealWaste)`** *(Exp B)* | **81.01%** | **80.67%** | **80.71%** | **80.50%** | **80.96%** | 260.83 ms | 22.62 MB |

---

## 5. Per-Class Metrics & Confusion Matrices

### 5.1 `TrashNet test` (`n = 343`) Per-Class Breakdown

| Class (Support) | Metric | Baseline CNN | MobileNetV2 (original) | Exp A (`TrashNet v2`) | Exp B (`Combined`) |
|---|---|---:|---:|---:|---:|
| `cardboard` (51) | P / R / **F1** | 84.09 / 72.55 / **77.89%** | 90.74 / 96.08 / **93.33%** | 95.83 / 90.20 / **92.93%** | 65.33 / 96.08 / **77.78%** |
| `glass` (85) | P / R / **F1** | 51.43 / 42.35 / **46.45%** | 88.57 / 72.94 / **80.00%** | 90.67 / 80.00 / **85.00%** | 78.26 / 84.71 / **81.36%** |
| `metal` (50) | P / R / **F1** | 40.91 / 36.00 / **38.30%** | 64.38 / 94.00 / **76.42%** | 70.77 / 92.00 / **80.00%** | 75.93 / 82.00 / **78.85%** |
| `paper` (90) | P / R / **F1** | 56.39 / 83.33 / **67.26%** | 90.00 / 80.00 / **84.71%** | 87.95 / 81.11 / **84.39%** | 91.89 / 75.56 / **82.93%** |
| `plastic` (58) | P / R / **F1** | 43.59 / 29.31 / **35.05%** | 67.57 / 43.10 / **52.63%** | 65.91 / 50.00 / **56.86%** | 63.89 / 39.66 / **48.94%** |
| `trash` (9) | P / R / **F1** | 0.00 / 0.00 / **0.00%** | 20.69 / 66.67 / **31.58%** | 21.43 / 66.67 / **32.43%** | 16.67 / 22.22 / **19.05%** |

### 5.2 `RealWaste test` (`n = 537`) Per-Class Breakdown

| Class (Support) | Metric | Baseline CNN | MobileNetV2 (original) | Exp A (`TrashNet v2`) | Exp B (`Combined`) |
|---|---|---:|---:|---:|---:|
| `cardboard` (69) | P / R / **F1** | 76.92 / 14.49 / **24.39%** | 30.77 / 28.99 / **29.85%** | 41.46 / 24.64 / **30.91%** | 82.46 / 68.12 / **74.60%** |
| `glass` (63) | P / R / **F1** | 14.29 / 22.22 / **17.39%** | 62.96 / 26.98 / **37.78%** | 58.82 / 31.75 / **41.24%** | 79.10 / 84.13 / **81.54%** |
| `metal` (118) | P / R / **F1** | 34.93 / 43.22 / **38.64%** | 47.80 / 83.05 / **60.68%** | 53.44 / 85.59 / **65.80%** | 84.48 / 83.05 / **83.76%** |
| `paper` (75) | P / R / **F1** | 20.61 / 36.00 / **26.21%** | 50.00 / 24.00 / **32.43%** | 55.32 / 34.67 / **42.62%** | 81.82 / 84.00 / **82.89%** |
| `plastic` (138) | P / R / **F1** | 36.57 / 35.51 / **36.03%** | 80.85 / 27.54 / **41.08%** | 80.65 / 36.23 / **50.00%** | 82.35 / 81.16 / **81.75%** |
| `trash` (74) | P / R / **F1** | 0.00 / 0.00 / **0.00%** | 12.74 / 27.03 / **17.32%** | 14.63 / 32.43 / **20.17%** | 73.81 / 83.78 / **78.48%** |

### 5.3 Confusion Matrices for the Newly Trained Models

#### `MobileNetV2 (TrashNet, fixed split)` — `TrashNet test` (`n = 343`, [PNG](file:///C:/smart-waste-segregation/Smart-Garbage-Segregation/results/evaluation/confusion_mobilenetv2_trashnet_v2__trashnet.png))
```text
               Predicted:
               cardboard  glass  metal  paper  plastic  trash   Support
cardboard [       46        1      0      3       1       0  ]   51
glass     [        0       68      8      0       9       0  ]   85
metal     [        0        2     46      0       2       0  ]   50
paper     [        1        0      5     73       2       9  ]   90
plastic   [        0        4      6      6      29      13  ]   58
trash     [        1        0      0      1       1       6  ]    9
```

#### `MobileNetV2 (TrashNet, fixed split)` — `RealWaste test` (`n = 537`, [PNG](file:///C:/smart-waste-segregation/Smart-Garbage-Segregation/results/evaluation/confusion_mobilenetv2_trashnet_v2__realwaste.png))
```text
               Predicted:
               cardboard  glass  metal  paper  plastic  trash   Support
cardboard [       17        0      6      6       0      40  ]   69
glass     [        1       20     14      4       8      16  ]   63
metal     [        2        4    101      0       2       9  ]  118
paper     [        8        0      4     26       0      37  ]   75
plastic   [        3        5     40      2      50      38  ]  138
trash     [       10        5     24      9       2      24  ]   74
```

#### `MobileNetV2 (TrashNet + RealWaste)` — `TrashNet test` (`n = 343`, [PNG](file:///C:/smart-waste-segregation/Smart-Garbage-Segregation/results/evaluation/confusion_mobilenetv2_combined__trashnet.png))
```text
               Predicted:
               cardboard  glass  metal  paper  plastic  trash   Support
cardboard [       49        0      0      1       1       0  ]   51
glass     [        0       72      7      0       6       0  ]   85
metal     [        0        7     41      0       2       0  ]   50
paper     [       12        1      2     68       3       4  ]   90
plastic   [       10       11      4      4      23       6  ]   58
trash     [        4        1      0      1       1       2  ]    9
```

#### `MobileNetV2 (TrashNet + RealWaste)` — `RealWaste test` (`n = 537`, [PNG](file:///C:/smart-waste-segregation/Smart-Garbage-Segregation/results/evaluation/confusion_mobilenetv2_combined__realwaste.png))
```text
               Predicted:
               cardboard  glass  metal  paper  plastic  trash   Support
cardboard [       47        0      3      7       5       7  ]   69
glass     [        0       53      1      1       7       1  ]   63
metal     [        0        5     98      0       9       6  ]  118
paper     [        6        0      1     63       1       4  ]   75
plastic   [        3        7     10      2     112       4  ]  138
trash     [        1        2      3      4       2      62  ]   74
```

---

## 6. Confidence Threshold Behavior on Test Sets

Comparing the validation-selected threshold (`0.50`) and conservative operating points (`0.60`, `0.75`, `0.90`) across both test sets:

| Model & Test Set | `t = 0.50` Cov / Acc | `t = 0.60` Cov / Acc | `t = 0.75` Cov / Acc | `t = 0.90` Cov / Acc |
|---|---|---|---|---|
| `Baseline CNN` — `TrashNet test` | 79.88% / 58.39% | 68.51% / 62.98% | 54.52% / 66.31% | 37.90% / 70.00% |
| `MobileNetV2 (original)` — `TrashNet test` | 92.42% / 78.86% | 83.97% / 80.90% | 71.72% / 86.59% | 50.44% / 91.91% |
| `Exp A (TrashNet v2)` — `TrashNet test` | 96.50% / 78.55% | 88.63% / 81.58% | 75.51% / 85.71% | 57.14% / 88.78% |
| `Exp B (Combined)` — `TrashNet test` | 93.00% / 78.37% | 85.13% / 83.56% | 72.30% / 88.31% | 52.19% / **94.97%** |
| `Baseline CNN` — `RealWaste test` | 77.65% / 28.06% | 62.94% / 28.70% | 43.02% / 28.57% | 24.21% / 33.85% |
| `MobileNetV2 (original)` — `RealWaste test` | 83.61% / 42.54% | 71.51% / 44.79% | 51.02% / 49.64% | 31.10% / 54.49% |
| `Exp A (TrashNet v2)` — `RealWaste test` | 88.45% / 45.89% | 78.58% / 47.16% | 58.85% / 51.27% | 37.80% / 54.68% |
| `Exp B (Combined)` — `RealWaste test` | 93.30% / **83.83%** | 85.10% / **86.87%** | 71.88% / **93.26%** | 58.10% / **94.87%** |

---

## 7. Artifact Inventory & Logs

- **New Model Checkpoints (not auto-promoted):**
  - [models/mobilenetv2_trashnet_v2.keras](file:///C:/smart-waste-segregation/Smart-Garbage-Segregation/models/mobilenetv2_trashnet_v2.keras)
  - [models/mobilenetv2_combined.keras](file:///C:/smart-waste-segregation/Smart-Garbage-Segregation/models/mobilenetv2_combined.keras)
- **Training Histories & Logs:**
  - [results/training_history_mobilenetv2_trashnet_v2.json](file:///C:/smart-waste-segregation/Smart-Garbage-Segregation/results/training_history_mobilenetv2_trashnet_v2.json)
  - [results/training_history_mobilenetv2_combined.json](file:///C:/smart-waste-segregation/Smart-Garbage-Segregation/results/training_history_mobilenetv2_combined.json)
  - [results/evaluation/train_trashnet_v2.log](file:///C:/smart-waste-segregation/Smart-Garbage-Segregation/results/evaluation/train_trashnet_v2.log)
  - [results/evaluation/train_combined.log](file:///C:/smart-waste-segregation/Smart-Garbage-Segregation/results/evaluation/train_combined.log)
- **Evaluation Outputs ([results/evaluation/](file:///C:/smart-waste-segregation/Smart-Garbage-Segregation/results/evaluation/)):**
  - [metrics.json](file:///C:/smart-waste-segregation/Smart-Garbage-Segregation/results/evaluation/metrics.json)
  - [summary.csv](file:///C:/smart-waste-segregation/Smart-Garbage-Segregation/results/evaluation/summary.csv)
  - Per-run prediction CSVs (`predictions_<model>__<dataset>.csv`) and confusion matrices (`confusion_<model>__<dataset>.png`) for all 8 runs.

---

## 8. Observed Warnings & Operational Notes

1. **Keras `shuffle=True` warning during training (`train_trashnet_v2.log`, `train_combined.log`):**  
   `UserWarning: 'shuffle=True' was passed, but will be ignored since the data x was provided as a tf.data.Dataset.` Harmless — `make_dataset(..., training=True)` explicitly shuffles via `.shuffle(len(paths), seed=SEED, reshuffle_each_iteration=True)`.
2. **CPU-only TensorFlow on Native Windows:**  
   `WARNING:tensorflow:TensorFlow GPU support is not available on native Windows for TensorFlow >= 2.11.` CPU training completed cleanly, taking ~35.3 min for Experiment A and ~3h 14m for Experiment B.
3. **PowerShell `stderr` wrapper lines in training logs:**  
   Lines 1–6 of both `.log` files show PowerShell's `NativeCommandError` header capturing TensorFlow/abseil C++ stderr notices (`oneDNN custom operations are on`, `cpu_feature_guard.cc`); both Python runs completed cleanly through model export and JSON saving.
4. **Legacy CNN `input_shape`/`input_dim` `UserWarning`:**  
   Loading [weights/modelnew.h5](file:///C:/smart-waste-segregation/Smart-Garbage-Segregation/weights/modelnew.h5) emits Keras `UserWarning: Do not pass an input_shape/input_dim argument to a layer` (pre-existing legacy model artifact).
5. **Repository Hygiene:**  
   `git status -s` shows the newly generated `.keras` checkpoints and training artifacts remain untracked on branch `feature/realwaste-integration` (no commit or push performed).

---

## 9. Post-Retraining Verification Summary

- **Full `pytest` Suite (`C:\Program Files\Python312\python.exe -m pytest tests test_baseline_smoke.py -v`):** **`30 passed, 3 warnings in 489.60s (0:08:09)`** (`0` failed, `0` skipped), including tests for `Data/curation_manifest.json` exclusions, disjoint stratified group splits, RealWaste cluster-grouped splits, validation threshold loading, Streamlit pages, evaluation pipeline, and model selection priority.
- **`.venv` Smoke Suite (`C:\smart-waste-segregation\.venv\Scripts\python.exe test_baseline_smoke.py`):** **All 6/6 checks passed**.
- **Direct Checkpoint Loading & Sample Prediction (`.venv` on `visualize/cardboard15.jpg`):**
  - `mobilenetv2_trashnet_v2.keras`: output shape `(6,)`, probability sum `1.000000`, top class `cardboard` (index `0`), confidence `0.9844` (`98.44%`).
  - `mobilenetv2_combined.keras`: output shape `(6,)`, probability sum `1.000000`, top class `cardboard` (index `0`), confidence `0.9985` (`99.85%`).
- **Streamlit UI (`AppTest` in `.venv`):**
  - Default sidebar selection remains index `0` (`MobileNetV2 (original)`) with uncalibrated fallback slider `0.60`.
  - Selecting `MobileNetV2 (TrashNet + RealWaste)` (index `2`) automatically updates the sidebar threshold to `0.50` (`Validation-selected (50%) — val accepted accuracy: 85.8%, coverage: 93.2%`).

