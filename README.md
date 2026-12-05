# Smart Waste Segregation Assistant (Seven-Class / Two-Bin Edition)

An end-to-end AI waste image classification application built for practical waste segregation. Given any uploaded photo or camera capture, the app predicts the waste item across **seven classes** (`cardboard`, `food`, `glass`, `metal`, `paper`, `plastic`, `trash`), applies a validation-calibrated confidence gate (`0.50`), and recommends either the **DEGRADABLE** or **NON-DEGRADABLE** bin with concise disposal guidance.

---

## 1. Core Objective & Two-Bin Rules

| Model Class (`Labels.txt`) | Recommended Bin | Disposal Instruction |
|---|---|---|
| `food` | **DEGRADABLE** | Put the food waste into the degradable bin. |
| `paper` | **DEGRADABLE** | Put clean, dry paper into the degradable bin. |
| `cardboard` | **DEGRADABLE** | Flatten clean, dry cardboard and put it into the degradable bin. |
| `plastic` | **NON-DEGRADABLE** | Empty and rinse plastic containers, then put them into the non-degradable bin. |
| `glass` | **NON-DEGRADABLE** | Empty, rinse, and carefully place glass items into the non-degradable bin. |
| `metal` | **NON-DEGRADABLE** | Empty and rinse metal cans or tins, then put them into the non-degradable bin. |
| `trash` | **NON-DEGRADABLE** | Put non-recyclable general waste into the non-degradable bin. |

- **Low-Confidence Manual Gate (`confidence < 0.50`):** Rather than guessing blindly, predictions below the threshold display `"Unable to identify this item confidently. Please check it manually."` and assign **no bin**.
- **Hazardous / E-Waste & Municipal Notice:** Every screen reminds users that e-waste (extension sockets, cables, earbuds, appliances), batteries, light bulbs, chemicals, medicines, and sanitary waste require dedicated hazardous/special-care collection, and local municipal rules take precedence.

---

## 2. End-to-End Work Completed (Project Evolution)

This version (`refactor/simple-seven-class-segregation`, branched from `feature/realwaste-integration` at `acb816f`) completes a full engineering cycle from audit to simplified production-ready system:

### Phase 1 — Baseline Audit & Leakage Discovery (Preserved in `archive/`)
- Audited the original 2023 repository by **Raison Sabu** and **Melbin Martin** (`docs/ORIGINAL_README.md`, `weights/modelnew.h5` custom CNN at `53.35%` accuracy on `Data/Test`, and `mobilenetv2_best.keras` at `76.09%`).
- Discovered and resolved exact cross-class duplicates in `Data/Train/` using `Data/curation_manifest.json` without altering source files on disk (`Data/Train/metal/metal91.jpg`, `Data/Train/glass/glass176.jpg`, `Data/Train/plastic/plastic332.jpg` excluded).
- Integrated UCI/MDPI **RealWaste** images (`mobilenetv2_trashnet_v2.keras`, `mobilenetv2_combined.keras`) and benchmarked all four 6-class checkpoints before archiving those legacy experiments safely under `archive/`.

### Phase 2 — Real-World Smartphone Testing & Architecture Diagnosis
- Manual tests on dim indoor smartphone photos (`mean luma = 45.4–68.1`) revealed that direct `224×224` squashing distorted elongated items and lack of lighting/contrast variation hurt robustness, while a multi-model sidebar selector, benchmark dashboard, and SQLite history added unnecessary complexity for end users.
- Diagnosed the root causes and redesigned the repository around **one clean model**, **one consistent square-padded pipeline**, **seven practical categories (including food waste)**, and **two clear disposal bins**.

### Phase 3 — Clean Seven-Class Dataset Preparation (`src/data_loader.py`)
Original datasets (`Data/Train/`, `Data/Test/`, and external `C:\Datasets\RealWaste\extracted\RealWaste\`) remain completely untouched. New unified train/validation/test splits were built under gitignored `Data/prepared/`:
- **TrashNet (`Data/Train`, minus 3 exclusions = `2,183`):** Near-duplicate clustered and split 80/20 via `StratifiedGroupKFold(n_splits=5, random_state=42)` into `1,746` train / `437` validation.
- **RealWaste (`3,998` mapped across 7 classes):** Mapped `Cardboard -> cardboard`, `Food Organics -> food`, `Glass -> glass`, `Metal -> metal`, `Paper -> paper`, `Plastic -> plastic`, `Miscellaneous Trash -> trash` (explicitly excluding `Vegetation` `436` and `Textile Trash` `318`). Deduplicated against TrashNet, clustered by perceptual similarity (`64-bit dhash <= 4`, `16×16` RGB MAE `<= 10.0`), and split 70/15/15 into `2,800` train / `599` validation / `599` test.

| Split | Cardboard | Food | Glass | Metal | Paper | Plastic | Trash | Total |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Train** | 605 | 287 | 626 | 841 | 753 | 985 | 449 | **4,546** |
| **Validation** | 139 | 62 | 146 | 190 | 176 | 223 | 100 | **1,036** |
| **Test** | 69 | 62 | 63 | 118 | 75 | 138 | 74 | **599** |

- **Zero-Leakage Audit (`Data/prepared/prep_report.json`):** `0` corrupt images, `0` excluded-file leaks, `0` cross-split cluster overlaps, `0` cross-split MD5 overlaps, `0` cross-split perceptual near-duplicate overlaps, and `0` MD5 overlap with legacy `Data/Test/`.

### Phase 4 — Unified Preprocessing, Training & Validation Calibration (`src/preprocessing.py`, `src/train.py`)
- **Consistent Preprocessing:** Both training and inference share EXIF orientation normalization (`ImageOps.exif_transpose`), `10 MB` size guard, and aspect-preserving LANCZOS scaling centered onto a neutral gray `(128, 128, 128)` `224×224` canvas (`pad_to_square`).
- **Model & Augmentation:** ImageNet-pretrained `MobileNetV2` (`2,422,855` total parameters) paired with `RandomFlip("horizontal")`, `RandomRotation(0.15)`, `RandomZoom(0.15)`, `RandomTranslation(0.1, 0.1)`, `RandomBrightness((-0.35, 0.20))`, `RandomContrast(0.25)`, and `Rescaling(1/127.5, offset=-1.0)`.
- **Two-Stage Training (`seed=42`, balanced class weights):**
  - *Stage 1 (Head warm-up, 10 epochs, frozen backbone, `Adam(1e-3)`):* `val_accuracy = 0.7857`.
  - *Stage 2 (Fine-tuning top 40 backbone layers with frozen `BatchNormalization`, 15 epochs, `Adam(1e-4)` + `ReduceLROnPlateau`):* reached **`val_accuracy = 0.8697`** (`val_bin_accuracy = 0.9566`).
- **Validation-Only Calibration:** Selected the lowest threshold in `0.50..0.90` achieving `>= 85%` validation accepted accuracy and `>= 50%` coverage without inspecting any test split: **`0.50`** (`87.94%` validation accepted accuracy, `97.68%` coverage), recorded in `results/training_history.json`.

### Phase 5 — Single-Page App & Automated Verification (`app.py`, `src/inference.py`, `src/bin_classifier.py`, `tests/`)
- Replaced legacy `Deployment/app.py` with a single-page Streamlit interface (`app.py`) featuring **Upload Image** and **Take Photo (Camera)** tabs, preview rendering, one-click **Classify Waste**, category probabilities expander, and no multi-model dropdown, comparison dashboard, or SQLite history clutter.
- Verified with **24 automated pytest checks** (`tests/test_preprocessing.py`, `tests/test_bin_classifier.py`, `tests/test_inference.py`, `tests/test_app_e2e.py`), including real `AppTest` click-through classification and held-out `food` recall assertions.

---

## 3. Repository & Folder Layout

```text
Smart-Garbage-Segregation/
├── app.py                              # Active single-page Streamlit UI
├── Labels.txt                          # 7 canonical class names (alphabetical)
├── requirements.txt                    # Core runtime and test dependencies
├── CLEANUP_REPORT.md                   # Complete inventory of refactored/archived files
├── README.md                           # Full project documentation (this file)
├── src/
│   ├── preprocessing.py                # EXIF-safe loader & neutral gray 224x224 square padding
│   ├── bin_classifier.py               # 7-class -> DEGRADABLE / NON-DEGRADABLE logic & notices
│   ├── data_loader.py                  # Dataset builder, zero-leakage verifier, metrics & calibration
│   ├── train.py                        # Two-stage MobileNetV2 trainer saving best .keras + history JSON
│   ├── inference.py                    # Cached WasteClassifier loading model + 0.50 threshold
│   └── evaluate.py                     # Held-out test evaluation, pair analysis & confusion plot
├── models/
│   └── waste_classifier.keras          # Trained 7-class MobileNetV2 checkpoint (~23.8 MB)
├── results/
│   ├── training_history.json           # Stage 1/2 logs & validation threshold table
│   └── evaluation/
│       ├── evaluation_metrics.json     # Full test & pair metrics
│       ├── confusion_matrix.png        # Annotated 7x7 test confusion matrix
│       └── SEVEN_CLASS_EVALUATION_REPORT.md
├── tests/                              # 24 unit, dataset-isolation, inference & AppTest E2E tests
├── Data/
│   ├── Train/                          # Original untouched TrashNet training images (2,186)
│   ├── Test/                           # Original untouched TrashNet test set (343)
│   ├── curation_manifest.json          # Documented cross-class duplicate exclusions (3 files)
│   ├── prepared/                       # Unified 7-class train/validation/test splits (6,181 images)
│   └── RealWaste/                      # Earlier 6-class prepared RealWaste copy (gitignored)
├── docs/ORIGINAL_README.md             # Original 2023 baseline README preserved
├── images/                             # Original repository figures preserved
├── visualize/                          # Visualization sample JPEGs preserved
└── archive/                            # Archived legacy 6-class models, code, reports & results
```

---

## 4. Setup & How to Run

Run all commands from the project root (`Smart-Garbage-Segregation/`):

```powershell
# 1. Activate environment (located one level above repo root at C:\smart-waste-segregation\.venv)
..\.venv\Scripts\Activate.ps1

# 2. Install dependencies if setting up on a fresh machine
pip install -r requirements.txt

# 3. Launch the Streamlit application locally
streamlit run app.py
```

Open **http://localhost:8501** in your browser. Use **Upload Image** or **Take Photo (Camera)** and click **Classify Waste**.

### Reproducing Dataset Prep, Training, Evaluation & Tests

```powershell
# Prepare & verify unified 7-class dataset splits under Data/prepared/
python -m src.data_loader --overwrite

# Re-verify splits without re-copying files
python -m src.data_loader --verify-only

# Train the 7-class MobileNetV2 model and calibrate threshold on validation only
python -m src.train

# Evaluate on Data/prepared/test and legacy Data/Test (diagnostic photos folder optional)
python -m src.evaluate
# Optional: python -m src.evaluate --diagnostic-dir "C:\path\to\phone_photos"

# Run all 24 automated unit, inference & Streamlit AppTest checks
python -m pytest tests -v
```

---

## 5. Verified Evaluation Metrics (`src/evaluate.py`)

### Primary 7-Class Held-Out Test (`Data/prepared/test`, 599 unseen images)

| Metric | Value |
|---|---:|
| **7-Class Accuracy** | **87.31%** |
| **Macro Precision / Recall / F1** | **0.8769 / 0.8729 / 0.8734** |
| **Weighted F1** | **0.8736** |
| **2-Bin Segregation Accuracy (`DEGRADABLE` vs `NON-DEGRADABLE`)** | **95.33%** |
| **Accepted Accuracy @ `0.50` Threshold** | **88.27%** (`588 / 599`, `98.16%` coverage) |
| **Manual Check Held (`< 0.50`)** | `11` images (`1.84%`) |
| **Single-Image CPU Inference Latency (50 samples)** | `597.82 ms` mean (`717.89 ms` p95) |

| Class | Bin | Precision | Recall | F1 | Support |
|---|---|---:|---:|---:|---:|
| `cardboard` | DEGRADABLE | 0.8730 | 0.7971 | 0.8333 | 69 |
| `food` | DEGRADABLE | **0.9821** | **0.8871** | **0.9322** | 62 |
| `glass` | NON-DEGRADABLE | 0.9206 | 0.9206 | 0.9206 | 63 |
| `metal` | NON-DEGRADABLE | 0.8952 | 0.9407 | 0.9174 | 118 |
| `paper` | DEGRADABLE | 0.8228 | 0.8667 | 0.8442 | 75 |
| `plastic` | NON-DEGRADABLE | 0.8915 | 0.8333 | 0.8614 | 138 |
| `trash` | NON-DEGRADABLE | 0.7529 | 0.8649 | 0.8050 | 74 |

- **Key Confusion Pairs:** `food <-> trash` (`4` total: `4 food -> trash`, `0 trash -> food`), `paper <-> cardboard` (`13`, same bin), `plastic <-> metal` (`14`, same bin), `glass <-> plastic` (`6`, same bin).

### Secondary Checks
- **Legacy TrashNet Test (`Data/Test`, 343 untouched 6-class images):** `78.13%` accuracy, **`93.29%` 2-bin accuracy**, **`0 / 343` `food` false positives**.
- **Small Out-of-Distribution Diagnostic Sample (8 dark indoor smartphone photos):** Material accuracy improved from `0/8` on the 6-class baseline to **`4/8 (50.0%)`**, with **`7/7` confident predictions (`>= 0.50`) routed to the exact right bin** (`DEGRADABLE` vs `NON-DEGRADABLE`) and `1` borderline photo (`45.41%`) safely held for manual verification.

---

## 6. Known Limitations

- **Domain Shift in Real-World Photos:** Training data comes from TrashNet (white studio posterboard) and RealWaste (overhead grey industrial conveyor belt). Cluttered household rooms, plates of cooked food, multi-object scenes, opaque consumer plastics under flash glare, and shiny electronics can still misclassify or confuse plastic/glass/metal.
- **Scope Exclusions:** RealWaste `Vegetation` (`436`) and `Textile Trash` (`318`) are intentionally excluded from the 7 classes; e-waste/hazardous items must never go into ordinary household bins.
- **Unnormalized SoftMax Scores:** Confidence scores represent SoftMax maxima gated against a validation-tuned threshold (`0.50`), not calibrated probabilities.
- **Archive & Weights Tracking Notice:** Legacy checkpoints (`archive/models/`, ~100.5 MB) and historical results (`archive/results/`) are retained on disk under `archive/` for academic traceability.

---

## 7. Credits & Dataset Citation

- **Original 2023 Baseline Project:** [Smart Garbage Segregation](https://github.com/raison024/Smart-Garbage-Segregation) by **Raison Sabu** and **Melbin Martin** (original repository structure, custom baseline CNN, oneAPI notebook, images, and original documentation preserved in [docs/ORIGINAL_README.md](docs/ORIGINAL_README.md)).
- **RealWaste Dataset:** S. Single, S. Iranmanesh, and R. Raad, *"RealWaste: A Novel Real-Life Data Set for Landfill Waste Classification Using Deep Learning"*, *Information*, 2023 (UCI Machine Learning Repository #908). Licensed under **CC BY-NC-SA 4.0**.
