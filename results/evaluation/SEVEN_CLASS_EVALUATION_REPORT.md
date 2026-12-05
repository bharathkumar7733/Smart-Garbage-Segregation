# Seven-Class MobileNetV2 Evaluation Report

## 1. Dataset Preparation & Zero-Leakage Audit

Unified seven-class splits were generated under `Data/prepared/{train,validation,test}/` via `src/data_loader.py` without modifying original `Data/Train/`, `Data/Test/`, or external `C:\Datasets\RealWaste\extracted\RealWaste\`.

- **Target Classes (`Labels.txt`):** `cardboard`, `food`, `glass`, `metal`, `paper`, `plastic`, `trash`
- **Source Mappings:**
  - TrashNet `Data/Train` (`2,186` minus `3` `Data/curation_manifest.json` exclusions = `2,183`) split 80/20 via `StratifiedGroupKFold` into `1,746` train / `437` validation.
  - RealWaste approved classes (`Cardboard`, `Food Organics -> food`, `Glass`, `Metal`, `Paper`, `Plastic`, `Miscellaneous Trash -> trash`; `3,998` images) grouped by near-duplicate clusters and split 70/15/15 into `2,800` train / `599` validation / `599` test.
  - Excluded RealWaste categories: `Vegetation` (`436`), `Textile Trash` (`318`).

| Split | Cardboard | Food | Glass | Metal | Paper | Plastic | Trash | Total |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Train** | 605 | 287 | 626 | 841 | 753 | 985 | 449 | **4,546** |
| **Validation** | 139 | 62 | 146 | 190 | 176 | 223 | 100 | **1,036** |
| **Test** | 69 | 62 | 63 | 118 | 75 | 138 | 74 | **599** |

**Integrity & Leakage Checks (`Data/prepared/prep_report.json`):**
- Corrupt/unreadable images: **0**
- Curated exclusion leaks (`metal91.jpg`, `glass176.jpg`, `plastic332.jpg`): **0**
- Cross-split cluster overlaps: **0**
- Cross-split MD5 overlaps (`train/val`, `train/test`, `val/test`): **0 / 0 / 0**
- Cross-split perceptual near-duplicate overlaps (`dhash <= 4` & thumbnail MAE check): **0 / 0 / 0**
- Overlap with untouched TrashNet `Data/Test/`: **0**

---

## 2. Training & Validation-Only Calibration

- **Model:** ImageNet-pretrained `MobileNetV2` (`2,422,855` total parameters) with aspect-preserving square padding (`pad_to_square`, LANCZOS onto `128,128,128` gray), `RandomFlip`, `RandomRotation(0.15)`, `RandomZoom(0.15)`, `RandomTranslation(0.1)`, `RandomBrightness((-0.35, 0.20))`, and `RandomContrast(0.25)`.
- **Schedule (`seed=42`, balanced class weights):**
  - Stage 1 (`10` epochs, frozen backbone, `Adam(1e-3)`): reached `val_accuracy = 0.7857`.
  - Stage 2 (`15` epochs, top `40` layers unfrozen with frozen `BatchNormalization`, `Adam(1e-4)` + `ReduceLROnPlateau`): reached **`val_accuracy = 0.8697`** (`val_loss = 0.4510` at Epoch 13).
- **Threshold Calibration (`Data/prepared/validation`, test sets untouched):**
  - Lowest candidate in `0.50..0.90` achieving `>= 85%` accepted accuracy and `>= 50%` coverage: **`0.50`** (`87.94%` accepted accuracy, `97.68%` coverage; validation `bin_accuracy = 95.66%`).

---

## 3. Primary 7-Class Held-Out Test Results (`Data/prepared/test`, 599 images)

| Summary Metric | Result |
|---|---:|
| **7-Class Accuracy** | **87.31%** |
| **Macro Precision** | **0.8769** |
| **Macro Recall** | **0.8729** |
| **Macro F1** | **0.8734** |
| **Weighted F1** | **0.8736** |
| **2-Bin Accuracy (`DEGRADABLE` vs `NON-DEGRADABLE`)** | **95.33%** |
| **Accepted Accuracy @ `0.50` threshold** | **88.27%** (`588 / 599`, `98.16%` coverage) |
| **Manual Check Held (`< 0.50`)** | `11` images (`1.84%`) |
| **Single-Image CPU Latency (50 samples)** | `597.82 ms` mean (`717.89 ms` p95) |

### Per-Class Performance

| Class | Bin | Precision | Recall | F1 | Support |
|---|---|---:|---:|---:|---:|
| `cardboard` | DEGRADABLE | 0.8730 | 0.7971 | 0.8333 | 69 |
| `food` | DEGRADABLE | **0.9821** | **0.8871** | **0.9322** | 62 |
| `glass` | NON-DEGRADABLE | 0.9206 | 0.9206 | 0.9206 | 63 |
| `metal` | NON-DEGRADABLE | 0.8952 | 0.9407 | 0.9174 | 118 |
| `paper` | DEGRADABLE | 0.8228 | 0.8667 | 0.8442 | 75 |
| `plastic` | NON-DEGRADABLE | 0.8915 | 0.8333 | 0.8614 | 138 |
| `trash` | NON-DEGRADABLE | 0.7529 | 0.8649 | 0.8050 | 74 |

### Key Confusion Pairs

| Pair | Direction Breakdown | Total Confusions | Same Bin? |
|---|---|---:|---|
| `food` vs `trash` | `food -> trash`: 4, `trash -> food`: 0 | 4 | No (Cross-bin) |
| `paper` vs `cardboard` | `paper -> cardboard`: 3, `cardboard -> paper`: 10 | 13 | Yes (`DEGRADABLE`) |
| `plastic` vs `metal` | `plastic -> metal`: 9, `metal -> plastic`: 5 | 14 | Yes (`NON-DEGRADABLE`) |
| `glass` vs `plastic` | `glass -> plastic`: 2, `plastic -> glass`: 4 | 6 | Yes (`NON-DEGRADABLE`) |

Confusion matrix plot saved at [results/evaluation/confusion_matrix.png](confusion_matrix.png).

### Test Threshold Sweep

| Threshold | Coverage | Accepted | Manual Check | Accepted Accuracy |
|---:|---:|---:|---:|---:|
| **0.50** (selected) | 98.16% | 588 | 11 | **88.27%** |
| 0.55 | 95.49% | 572 | 27 | 88.64% |
| 0.60 | 93.16% | 558 | 41 | 89.61% |
| 0.70 | 89.48% | 536 | 63 | 90.49% |
| 0.80 | 82.47% | 494 | 105 | 93.12% |
| 0.90 | 75.13% | 450 | 149 | 95.11% |

---

## 4. Secondary Benchmark: Legacy TrashNet `Data/Test` (343 images, 6 classes)

Evaluated read-only without retraining:
- **6-Class Accuracy:** `78.13%` (`bin_accuracy = 93.29%`)
- **6-Class Macro F1:** `0.7246`
- **False-positive `food` predictions on non-food TrashNet images:** **`0` (`0 / 343`)**

---

## 5. Diagnostic Smartphone Camera Evaluation (8 User Photos — Diagnostic Only)

Evaluated strictly as an out-of-distribution diagnostic check on the 8 dark indoor phone photos (`mean luma = 45.4–68.1`, excluded from training & validation):

| Photo | Actual Material | Predicted Material | Confidence | Status / Bin Recommended | Bin Correct? |
|---|---|---|---:|---|---|
| `11.18.45 AM` | `metal` | `metal` | 99.76% | `NON-DEGRADABLE` | Yes |
| `11.20.17 AM` | `plastic` | `glass` | 77.06% | `NON-DEGRADABLE` | Yes |
| `11.21.48 AM` | `plastic` | `plastic` | 45.41% | **Manual Check** (`< 0.50`) | Held safely |
| `11.24.14 AM` | `plastic` | `plastic` | 86.57% | `NON-DEGRADABLE` | Yes |
| `11.24.31 AM` | `paper` | `paper` | 98.44% | `DEGRADABLE` | Yes |
| `11.24.48 AM` | `plastic` | `glass` | 95.18% | `NON-DEGRADABLE` | Yes |
| `11.25.02 AM` | `plastic` | `metal` | 99.92% | `NON-DEGRADABLE` | Yes |
| `11.25.41 AM` | `plastic` | `metal` | 54.19% | `NON-DEGRADABLE` | Yes |

- **Material accuracy:** improved from `0 / 8 (0%)` on the old six-class baseline to **`4 / 8 (50.0%)`**.
- **Bin recommendation accuracy:** **`7 / 7 (100%)`** of accepted predictions (`>= 0.50`) routed to the exact right bin (`DEGRADABLE` vs `NON-DEGRADABLE`), while the lowest-confidence dark photo (`45.41%`) was safely routed to manual check.
- **Observed Limitation:** Glossy opaque consumer plastics (`#2`, `#6`, `#8`) and electrical accessories (`#7` extension socket) remain prone to fine-grained polymer-vs-glass/metal confusion under indoor flash glare; the app explicitly advises special-care/e-waste separation for electrical items and cables.
