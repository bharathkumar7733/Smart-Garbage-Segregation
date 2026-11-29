# Phase 2 Verification Audit Report: Smart Waste Segregation

## 1. Audit Overview & Objectives
This audit independently verifies the reproducibility, numerical precision, and methodological integrity of the Phase 2 MobileNetV2 transfer learning pipeline and its comparative evaluation against the baseline Custom CNN.

### Constraints Honored:
- Zero model retraining was performed.
- Model checkpoints were strictly preserved without modification.
- Existing Phase 1 and Phase 2 result artifacts were left untouched.
- All verification calculations were derived directly from re-evaluating the saved checkpoints on the held-out test split.

---

## 2. Checkpoint Identity & Checksum Verification

| Model | File Path | File Size | Parameter Count | SHA256 Checksum |
|---|---|---|---|---|
| **Baseline Custom CNN** | [`weights/modelnew.h5`](file:///c:/smart-waste-segregation/Smart-Garbage-Segregation/weights/modelnew.h5) | 32.60 MB (34,186,712 B) | 2,843,910 | `2b15bc27c370c2a6c38a8c69b60a22eea4d8a86b3b2df28f797db9a3e64ffcae` |
| **MobileNetV2 Best** | [`models/mobilenetv2_best.keras`](file:///c:/smart-waste-segregation/Smart-Garbage-Segregation/models/mobilenetv2_best.keras) | 22.62 MB (23,716,514 B) | 2,422,726 | `46d4a056d90c31b038424b3d414f66328f96d760dec7ee8b064012e407e63a3f` |

- **Verification Finding**: The checkpoint evaluated during this audit matches the exact model saved at the conclusion of Phase 2 training.

---

## 3. Training Isolation & Test Set Zero-Leakage Audit
Code audit of [`src/train_mobilenet.py`](file:///c:/smart-waste-segregation/Smart-Garbage-Segregation/src/train_mobilenet.py) and training logs [`results/training_history_mobilenetv2.json`](file:///c:/smart-waste-segregation/Smart-Garbage-Segregation/results/training_history_mobilenetv2.json):
1. **Dataset Ingestion**:
   - `create_datasets()` was configured strictly with `directory=str(DATA_TRAIN_DIR)` (`Data/Train`).
   - The directory `Data/Test` was **never imported, referenced, or passed** into `fit()`.
2. **Checkpoint Selection**:
   - `ModelCheckpoint` monitored `val_loss`.
   - `EarlyStopping` monitored `val_loss`.
   - `ReduceLROnPlateau` monitored `val_loss`.
   - The validation set (`val_ds`) was derived exclusively as a deterministic 20% validation split (437 images, `seed=42`) from `Data/Train`.
3. **Audit Finding**: **Zero Data Leakage Confirmed.** The held-out test split (`Data/Test`) remained 100% unseen until post-training evaluation.

---

## 4. Preprocessing, Resolution, and Label Order Audit

| Feature | Baseline Custom CNN | MobileNetV2 Transfer Learning | Audit Status |
|---|---|---|---|
| **Input Dimensions** | `(300, 300, 3)` | `(224, 224, 3)` | **Verified** |
| **Normalization / Preprocessing** | Rescaled by `1 / 255.0` $\rightarrow [0.0, 1.0]$ | In-graph `Rescaling(scale=1/127.5, offset=-1)` $\rightarrow [-1.0, 1.0]$ | **Verified** |
| **Interpolation** | LANCZOS high-quality resampling | LANCZOS high-quality resampling | **Verified** |
| **Color Channels** | Forced RGB (converted from RGBA/Grayscale) | Forced RGB (converted from RGBA/Grayscale) | **Verified** |
| **Class Label Order** | `[cardboard, glass, metal, paper, plastic, trash]` | `[cardboard, glass, metal, paper, plastic, trash]` | **Verified** (Alphabetical 0–5) |

---

## 5. Latency & Timing Methodology Audit

- **Host Hardware**: Intel64 Family 6 Model 154, 12 Logical Cores, GenuineIntel, Windows 11.
- **Timing Protocol**: Single-sample batch inference (`batch_size=1`) using Python high-resolution clock (`time.perf_counter`).
- **Warmup**: 10 warmup batches executed prior to timed runs.
- **Memory Decoupling**: All test images were preprocessed and preloaded into system RAM before measurement, isolating purely computational inference latency from filesystem read times.
- **Results**:
  - Baseline CNN: Mean `103.61 ms` | Median `102.03 ms` | P95 `115.53 ms`
  - MobileNetV2: Mean `115.49 ms` | Median `114.86 ms` | P95 `125.47 ms`
  - The ~11.8 ms difference is consistent across multiple runs.

---

## 6. Mathematical Consistency Verification (Confusion Matrix vs Metrics)

Direct verification recalculating metrics from Confusion Matrix elements:
$$\text{Precision} = \frac{TP}{TP + FP}, \quad \text{Recall} = \frac{TP}{TP + FN}, \quad F_1 = 2 \cdot \frac{\text{Precision} \cdot \text{Recall}}{\text{Precision} + \text{Recall}}$$

### Baseline Custom CNN Confusion Matrix
```
               Predicted:
               cardboard  glass  metal  paper  plastic  trash   Total (Support)
cardboard [       37        2      0      3       8       1  ]   51
glass     [        2       36     16     17      10       4  ]   85
metal     [        1       13     18     14       0       4  ]   50
paper     [        1        7      4     75       2       1  ]   90
plastic   [        1       10      6     21      17       3  ]   58
trash     [        2        2      0      3       2       0  ]    9
-------------------------------------------------------------------------
Predicted Total:  44       70     44    133      39      13     343
```

- **Accuracy**: $\frac{37 + 36 + 18 + 75 + 17 + 0}{343} = \frac{183}{343} = \mathbf{53.35\%}$
- **Cardboard**: $TP=37, FP=7, FN=14 \implies P = \frac{37}{44} = 84.09\%, R = \frac{37}{51} = 72.55\%, F_1 = \mathbf{77.89\%}$
- **Glass**: $TP=36, FP=34, FN=49 \implies P = \frac{36}{70} = 51.43\%, R = \frac{36}{85} = 42.35\%, F_1 = \mathbf{46.45\%}$
- **Metal**: $TP=18, FP=26, FN=32 \implies P = \frac{18}{44} = 40.91\%, R = \frac{18}{50} = 36.00\%, F_1 = \mathbf{38.30\%}$
- **Paper**: $TP=75, FP=58, FN=15 \implies P = \frac{75}{133} = 56.39\%, R = \frac{75}{90} = 83.33\%, F_1 = \mathbf{67.26\%}$
- **Plastic**: $TP=17, FP=22, FN=41 \implies P = \frac{17}{39} = 43.59\%, R = \frac{17}{58} = 29.31\%, F_1 = \mathbf{35.05\%}$
- **Trash**: $TP=0, FP=13, FN=9 \implies P = \frac{0}{13} = \mathbf{0.00\%}, R = \frac{0}{9} = \mathbf{0.00\%}, F_1 = \mathbf{0.00\%}$

---

### MobileNetV2 Transfer Learning Confusion Matrix
```
               Predicted:
               cardboard  glass  metal  paper  plastic  trash   Total (Support)
cardboard [       49        0      0      2       0       0  ]   51
glass     [        0       62     14      0       8       1  ]   85
metal     [        0        1     47      0       2       0  ]   50
paper     [        4        0      3     72       1      10  ]   90
plastic   [        0        7      9      5      25      12  ]   58
trash     [        1        0      0      1       1       6  ]    9
-------------------------------------------------------------------------
Predicted Total:  54       70     73     80      37      29     343
```

- **Accuracy**: $\frac{49 + 62 + 47 + 72 + 25 + 6}{343} = \frac{261}{343} = \mathbf{76.09\%}$
- **Cardboard**: $TP=49, FP=5, FN=2 \implies P = \frac{49}{54} = 90.74\%, R = \frac{49}{51} = 96.08\%, F_1 = \mathbf{93.33\%}$
- **Glass**: $TP=62, FP=8, FN=23 \implies P = \frac{62}{70} = 88.57\%, R = \frac{62}{85} = 72.94\%, F_1 = \mathbf{80.00\%}$
- **Metal**: $TP=47, FP=26, FN=3 \implies P = \frac{47}{73} = 64.38\%, R = \frac{47}{50} = 94.00\%, F_1 = \mathbf{76.42\%}$
- **Paper**: $TP=72, FP=8, FN=18 \implies P = \frac{72}{80} = 90.00\%, R = \frac{72}{90} = 80.00\%, F_1 = \mathbf{84.71\%}$
- **Plastic**: $TP=25, FP=12, FN=33 \implies P = \frac{25}{37} = 67.57\%, R = \frac{25}{58} = 43.10\%, F_1 = \mathbf{52.63\%}$
- **Trash**: $TP=6, FP=23, FN=3 \implies P = \frac{6}{29} = 20.69\%, R = \frac{6}{9} = \mathbf{66.67\%}, F_1 = \mathbf{31.58\%}$

- **Mathematical Audit Verdict**: All metrics and confusion matrix values are **100% mathematically verified and consistent**.

---

## 7. Comparative Audit Summary Table

| Metric | Baseline Custom CNN | MobileNetV2 Transfer Learning | Verified Delta | Status |
|---|---|---|---|---|
| **Accuracy** | 53.35% (183/343) | **76.09% (261/343)** | **+22.74%** | **Confirmed** |
| **Macro Precision** | 46.07% | **70.33%** | **+24.26%** | **Confirmed** |
| **Macro Recall** | 43.92% | **75.46%** | **+31.54%** | **Confirmed** |
| **Macro F1-Score** | 44.16% | **69.78%** | **+25.62%** | **Confirmed** |
| **Weighted F1-Score** | 52.25% | **76.80%** | **+24.55%** | **Confirmed** |
| **Trash Recall** | 0.00% (0/9) | **66.67% (6/9)** | **+66.67%** | **Confirmed** |
| **Trash F1-Score** | 0.00% | **31.58%** | **+31.58%** | **Confirmed** |
| **Model Size** | 32.60 MB | **22.62 MB** | **-9.98 MB (-30.6%)** | **Confirmed** |
| **Parameters** | 2,843,910 | **2,422,726** | **-421,184 (-14.8%)** | **Confirmed** |
| **Mean CPU Latency** | 103.61 ms | 115.49 ms | +11.88 ms | **Confirmed** |

---

## 8. Artifacts Generated in Audit Directory (`results/verification/`)
- [`results/verification/audit_report.md`](file:///c:/smart-waste-segregation/Smart-Garbage-Segregation/results/verification/audit_report.md)
- [`results/verification/audit_metrics.json`](file:///c:/smart-waste-segregation/Smart-Garbage-Segregation/results/verification/audit_metrics.json)
- [`results/verification/per_class_audit.csv`](file:///c:/smart-waste-segregation/Smart-Garbage-Segregation/results/verification/per_class_audit.csv)
- [`results/verification/baseline_predictions.json`](file:///c:/smart-waste-segregation/Smart-Garbage-Segregation/results/verification/baseline_predictions.json) (all 343 individual predictions with probabilities and timings)
- [`results/verification/mobilenetv2_predictions.json`](file:///c:/smart-waste-segregation/Smart-Garbage-Segregation/results/verification/mobilenetv2_predictions.json) (all 343 individual predictions with probabilities and timings)
- [`results/verification/confusion_matrices_audit.png`](file:///c:/smart-waste-segregation/Smart-Garbage-Segregation/results/verification/confusion_matrices_audit.png)

---

## 9. Conclusion & Audit Sign-Off
The evaluation of both models on the test set is completely reproducible and mathematically sound. No data leakage occurred, input resolutions and preprocessing pipelines are verified, and the MobileNetV2 model's +22.74% accuracy gain and jump from 0% to 66.67% trash recall are fully validated.
