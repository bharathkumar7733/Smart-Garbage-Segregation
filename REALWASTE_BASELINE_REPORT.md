# RealWaste Dataset Preparation and Pre-Retraining Baseline Evaluation Report

**Branch:** `feature/realwaste-integration`  
**Repository:** `C:\smart-waste-segregation\Smart-Garbage-Segregation`  
**Source Dataset:** `C:\Datasets\RealWaste\extracted\RealWaste\` (`https://github.com/sam-single/realwaste`, CC BY-NC-SA 4.0)  
**Archive Preserved At:** `C:\Datasets\RealWaste\realwaste-sam-single.zip` (657.10 MB, verified)  
**Prepared Output:** `Data/RealWaste/` *(gitignored; original extracted files preserved untouched)*  
**Date:** 2026-11-30

---

## 1. Dataset Counts & Class Mapping

Out of **4,752** verified readable `524x524` RGB `.jpg` images in RealWaste:
- **3,587 images** across 6 compatible categories were mapped and copied into `Data/RealWaste/`:
  - `Cardboard` (461) → `cardboard`
  - `Glass` (420) → `glass`
  - `Metal` (790) → `metal`
  - `Paper` (500) → `paper`
  - `Plastic` (921) → `plastic`
  - `Miscellaneous Trash` (495) → `trash`
- **1,165 images** across 3 incompatible categories were excluded from preparation:
  - `Food Organics`: **411**
  - `Textile Trash`: **318**
  - `Vegetation`: **436**

---

## 2. Split Statistics (Deterministic Cluster-Grouped 70 / 15 / 15)

Generated via `src/prepare_realwaste.py` (`seed=42`) into `Data/RealWaste/{train,val,test}/<class>/` and logged in `Data/RealWaste/manifest.csv` & `Data/RealWaste/prep_report.json`:

| Project Class | Source Class | Total Prepared | Train (~70%) | Val (~15%) | Test (~15%) |
|---|---|---:|---:|---:|---:|
| `cardboard` | `Cardboard` | 461 | 323 | 69 | 69 |
| `glass` | `Glass` | 420 | 294 | 63 | 63 |
| `metal` | `Metal` | 790 | 554 | 118 | 118 |
| `paper` | `Paper` | 500 | 350 | 75 | 75 |
| `plastic` | `Plastic` | 921 | 645 | 138 | 138 |
| `trash` | `Miscellaneous Trash` | 495 | 347 | 74 | 74 |
| **Total** | **6 Classes** | **3,587** | **2,513** | **537** | **537** |

### Combined Training/Validation Dry-Run Split (Verified Without Training)
Combining curated TrashNet (`1,746` train / `437` val) + RealWaste (`2,513` train / `537` val) via `common.build_splits_with_report("combined", labels)` yields **4,259 training** and **974 validation** images with **zero test images (`Data/Test` or `Data/RealWaste/test`) included**:
- `cardboard`: 605 train / 139 val
- `glass`: 626 train / 146 val
- `metal`: 841 train / 190 val
- `paper`: 753 train / 176 val
- `plastic`: 985 train / 223 val
- `trash`: 449 train / 100 val

---

## 3. Duplicate Detection & Data Integrity Verification

- **Cross-Dataset Exact MD5 Duplicates (RealWaste vs TrashNet `Data/Train` + `Data/Test`):** **0**
- **Cross-Dataset Perceptual Near-Duplicates (`dHash <= 4` and `16x16` RGB MAE `<= 10.0`):** **0**
- **Intra-RealWaste Exact MD5 Duplicates:** **0**
- **Cross-Class Near-Duplicate Conflicts Within RealWaste:** **0**
- **Intra-RealWaste Perceptual Near-Duplicate Groups Found:** **3 clusters** (total `3,584` clusters across `3,587` images); every cluster was assigned cleanly to a single split (`train`), keeping all 3 near-duplicate pairs together:
  - `rw_c00511` (`glass`, split=`train`): `Glass_144.jpg`, `Glass_325.jpg`
  - `rw_c00664` (`glass`, split=`train`): `Glass_282.jpg`, `Glass_284.jpg`
  - `rw_c01009` (`metal`, split=`train`): `Metal_216.jpg`, `Metal_217.jpg`
- **Integrity Verification Passed (`verify_rw_integrity.py`):**
  - All 6 expected folders present in `train`, `val`, `test`; `0` unreadable out of `3,587` copied files.
  - **0 MD5 overlaps** and **0 `cluster_id` overlaps** across `train`, `val`, and `test`.
  - Original downloaded files untouched: `4,752` `.jpg` images still in `C:\Datasets\RealWaste\extracted\RealWaste\`.
  - Original `Data/Test` untouched: `343` files, manifest SHA-256 `2de5dd907fa20d372676e818cbf5738db7180b8411289d4bd8b3244f92d6f887`.
  - Existing checkpoints untouched:
    - `models/mobilenetv2_best.keras`: SHA-256 `46d4a056d90c31b038424b3d414f66328f96d760dec7ee8b064012e407e63a3f`
    - `weights/modelnew.h5`: SHA-256 `2b15bc27c370c2a6c38a8c69b60a22eea4d8a86b3b2df28f797db9a3e64ffcae`
  - Historical results (`results/baseline/`, `results/model_comparison/`, `results/verification/`) preserved completely untouched.

---

## 4. Excluded Files Summary

- **Unreadable / Corrupt Files Excluded:** `0`
- **Duplicate / Conflict Files Excluded:** `0`
- **Source Category Directories Excluded (Incompatible with 6-Class Taxonomy):** `Food Organics` (411 images), `Textile Trash` (318 images), `Vegetation` (436 images) — **1,165 images total**.

---

## 5. Pre-Retraining Baseline Results on `RealWaste test` (537 Images)

Evaluated via `src/evaluate_models.py` (outputs saved separately under [results/evaluation/](file:///C:/smart-waste-segregation/Smart-Garbage-Segregation/results/evaluation/)):

### Overall Comparison (`RealWaste test`, n = 537)

| Model | Accuracy | Macro Precision | Macro Recall | Macro F1 | Weighted F1 | Median Latency | File Size |
|---|---:|---:|---:|---:|---:|---:|---:|
| `MobileNetV2 (original)` (`mobilenetv2_best.keras`) | **39.29%** | **47.52%** | **36.26%** | **36.52%** | **39.07%** | 448.60 ms | 22.62 MB |
| `Baseline Custom CNN (original)` (`modelnew.h5`) | **28.12%** | 30.55% | 25.24% | 23.78% | 26.58% | **127.88 ms** | 32.60 MB |

### Per-Class Metrics on `RealWaste test`

| Class | Support | MobileNetV2 Precision | MobileNetV2 Recall | MobileNetV2 F1 | Baseline CNN Precision | Baseline CNN Recall | Baseline CNN F1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| `cardboard` | 69 | 30.77% | 28.99% | **29.85%** | 76.92% | 14.49% | 24.39% |
| `glass` | 63 | 62.96% | 26.98% | **37.78%** | 14.29% | 22.22% | 17.39% |
| `metal` | 118 | 47.80% | **83.05%** | **60.68%** | 34.93% | 43.22% | 38.64% |
| `paper` | 75 | 50.00% | 24.00% | **32.43%** | 20.61% | 36.00% | 26.21% |
| `plastic` | 138 | **80.85%** | 27.54% | **41.08%** | 36.57% | 35.51% | 36.03% |
| `trash` | 74 | 12.74% | 27.03% | **17.32%** | 0.00% | 0.00% | 0.00% |

### Confusion Matrices (`RealWaste test`)

**MobileNetV2 (original)** ([confusion_mobilenetv2_best__realwaste.png](file:///C:/smart-waste-segregation/Smart-Garbage-Segregation/results/evaluation/confusion_mobilenetv2_best__realwaste.png)):
```text
               Predicted:
               cardboard  glass  metal  paper  plastic  trash   Support
cardboard [       20        0      6      5       0      38  ]   69
glass     [        3       17     22      2       5      14  ]   63
metal     [        3        4     98      1       2      10  ]  118
paper     [       16        0      2     18       0      39  ]   75
plastic   [        4        4     54      2      38      36  ]  138
trash     [       19        2     23      8       2      20  ]   74
```

**Baseline Custom CNN (original)** ([confusion_baseline_cnn__realwaste.png](file:///C:/smart-waste-segregation/Smart-Garbage-Segregation/results/evaluation/confusion_baseline_cnn__realwaste.png)):
```text
               Predicted:
               cardboard  glass  metal  paper  plastic  trash   Support
cardboard [       10       11     19     18      11       0  ]   69
glass     [        0       14     10      5      34       0  ]   63
metal     [        1       15     51     27      17       7  ]  118
paper     [        1        7     24     27       9       7  ]   75
plastic   [        1       34     22     31      49       1  ]  138
trash     [        0       17     20     23      14       0  ]   74
```

---

## 6. Head-to-Head Comparison: `TrashNet test` vs. `RealWaste test`

| Model | Test Set | Samples | Accuracy | Macro Precision | Macro Recall | Macro F1 | Weighted F1 |
|---|---|---:|---:|---:|---:|---:|---:|
| `MobileNetV2 (original)` | `TrashNet test` | 343 | **76.09%** | 70.33% | 75.46% | **69.78%** | 76.80% |
| `MobileNetV2 (original)` | `RealWaste test` | 537 | **39.29%** | 47.52% | 36.26% | **36.52%** | 39.07% |
| *Domain-Shift Delta (MobileNetV2)* | *RealWaste - TrashNet* | — | **-36.80%** | -22.81% | -39.20% | **-33.26%** | -37.73% |
| `Baseline Custom CNN (original)` | `TrashNet test` | 343 | **53.35%** | 46.07% | 43.92% | **44.16%** | 52.25% |
| `Baseline Custom CNN (original)` | `RealWaste test` | 537 | **28.12%** | 30.55% | 25.24% | **23.78%** | 26.58% |
| *Domain-Shift Delta (Baseline CNN)* | *RealWaste - TrashNet* | — | **-25.23%** | -15.52% | -18.68% | **-20.38%** | -25.67% |

### Key Diagnostic Takeaways
1. **Severe Domain-Shift Degradation:** Both TrashNet-trained models lose roughly half their accuracy on real-world landfill waste (`76.09% → 39.29%` for MobileNetV2, `53.35% → 28.12%` for Baseline CNN).
2. **`trash` Over-Prediction Under Complex Backgrounds:** Because `mobilenetv2_best.keras` was trained on plain-background TrashNet images with heavy `trash` class weight (`2.8464`) and a faulty validation split (`plastic` + `trash` only), cluttered landfill backgrounds cause it to route `38/69` `cardboard`, `39/75` `paper`, and `36/138` `plastic` images into `trash` (`157` predicted as `trash`, `12.74%` precision).
3. **`plastic`/`glass` → `metal` Confusion:** Specular highlights and deformed landfill plastics (`54/138` `plastic`) and glass (`22/63` `glass`) are heavily misclassified as `metal`.
4. **Overconfident Errors Under Domain Shift:** Even at a `0.90` softmax threshold on `RealWaste test`, `MobileNetV2 (original)` accepts `31.1%` of samples with only `54.49%` accuracy — strongly motivating retraining with fixed stratified splits and combined-domain training data.

---

## 7. Remaining Limitations & Verification Status

- **Tests Executed After All Edits:** `pytest tests test_baseline_smoke.py -v` passed **30/30** (`0` failed, `0` skipped).
- **Retraining Pending Approval:** Only `mobilenetv2_best.keras` and `weights/modelnew.h5` exist right now (`mobilenetv2_trashnet_v2.keras` and `mobilenetv2_combined.keras` have not been trained yet).
- **Class Coverage Limitation:** Even after retraining with RealWaste, the classifier remains a closed-set 6-class model (`Food Organics`, `Textile Trash`, and `Vegetation` are excluded; wet/sanitary/special-care items still require human verification).
- **License Constraint:** RealWaste images carry **CC BY-NC-SA 4.0** per the author's repository `README.md` (non-commercial academic use only).

---

## 8. Commands Ready for Next Approved Stage (Retraining & Evaluation)

```powershell
cd C:\smart-waste-segregation\Smart-Garbage-Segregation

# 1. Train fixed-split TrashNet MobileNetV2 (uses curated Data/Train split -> models/mobilenetv2_trashnet_v2.keras)
..\.venv\Scripts\python.exe src\train_mobilenet.py --data trashnet

# 2. Train combined TrashNet + RealWaste MobileNetV2 (uses 4,259 train / 974 val -> models/mobilenetv2_combined.keras)
..\.venv\Scripts\python.exe src\train_mobilenet.py --data combined

# 3. Evaluate all four models cleanly on separate TrashNet test (343) and RealWaste test (537)
..\.venv\Scripts\python.exe src\evaluate_models.py
```
