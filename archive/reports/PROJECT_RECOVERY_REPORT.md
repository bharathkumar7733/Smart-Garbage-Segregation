# Project Recovery & Codebase Audit Report — Smart Waste Segregation Assistant

**Repository Path:** `C:\smart-waste-segregation\Smart-Garbage-Segregation`  
**Audit Date:** 2026-11-29  
**Current Branch:** `feature/model-comparison` (uncommitted working tree on top of `faad89b`)

---

## 1. Project Overview

**Smart Waste Segregation Assistant** (repository title: **Smart Garbage Segregation**) is an AI-based image classification application built for waste sorting across **six material categories**:

1. `cardboard`
2. `glass`
3. `metal`
4. `paper`
5. `plastic`
6. `trash`

### Project Origin & Evolution Observed in the Repo
- **Phase 0 (Original 2023 GitHub Baseline — Raison Sabu / Melbin Martin):** An Intel oneAPI / oneDNN student project (`smart_garbage.ipynb`, `weights/modelnew.h5`, `Deployment/app.py`, `Deployment/utils.py`, `Labels.txt`, TrashNet-style `Data/`). It trained a custom 3-conv-layer Sequential CNN for 10 epochs without validation splitting, augmentation, or class weights, and wrapped it in a basic Streamlit app.
- **Phase 1 & Phase 2 Recovery/Benchmarking Work (2026-10-12, currently uncommitted on branch `feature/model-comparison`):**
  - Refactored `Deployment/utils.py` and `Deployment/app.py` for Pillow 10+ / Python 3.12 compatibility, added `@st.cache_resource` / `@st.cache_data`, added a confidence warning slider and probability distribution bars, and created `test_baseline_smoke.py` and `evaluate_baseline.py`.
  - Built and trained a **MobileNetV2 transfer learning model** (`src/train_mobilenet.py` → `models/mobilenetv2_best.keras`) using an 80/20 train/val split from `Data/Train`, data augmentation, class weighting, and 2-stage fine-tuning.
  - Ran a head-to-head comparison (`src/evaluate_comparison.py`) and an independent reproducibility/zero-leakage audit (`src/audit_verification.py`), proving MobileNetV2 improves test accuracy from **53.35% → 76.09%** (+22.74%) and `trash` recall from **0.00% → 66.67%**.
- **Where work stopped:** Immediately after completing and auditing the MobileNetV2 benchmark (`results/verification/audit_report.md` at `2026-10-12 18:21`). **MobileNetV2 has not yet been integrated into the Streamlit app**, and application-level features (disposal recommendations, SQLite prediction history, CSV export, comparison dashboard UI, and real-world image evaluation) have **not been built yet**.

---

## 2. Complete Folder Structure

```text
C:\smart-waste-segregation\
├── .venv\                                      # Python 3.12.4 virtual environment (lives in PARENT folder, not repo root)
└── Smart-Garbage-Segregation\
    ├── .git\                                   # Git repository metadata (HEAD on feature/model-comparison)
    ├── .gitignore                              # Ignores __pycache__, .venv, IDE files, scratch/, etc.
    ├── Labels.txt                              # Canonical 6 class labels (alphabetical, lines 1–6)
    ├── README.md                               # Project overview + newly added local run & benchmark docs
    ├── smart_garbage.ipynb                     # Original 2023 Intel oneAPI training & testing notebook (42 cells)
    ├── evaluate_baseline.py                    # Standalone evaluation script for Baseline CNN on Data/Test
    ├── test_baseline_smoke.py                  # 6 smoke tests for labels, baseline model, preprocessing, sample inference
    ├── Data\
    │   ├── Train\                              # 2,186 .jpg training images across 6 category subfolders
    │   │   ├── cardboard\ (352)
    │   │   ├── glass\     (416)
    │   │   ├── metal\     (360)
    │   │   ├── paper\     (504)
    │   │   ├── plastic\   (426)
    │   │   └── trash\     (128)
    │   └── Test\                               # 343 .jpg held-out test images across 6 category subfolders
    │       ├── cardboard\ (51)
    │       ├── glass\     (85)
    │       ├── metal\     (50)
    │       ├── paper\     (90)
    │       ├── plastic\   (58)
    │       └── trash\     (9)
    ├── Deployment\
    │   ├── __pycache__\                        # Compiled Python bytecode for utils.py
    │   ├── app.py                              # Streamlit web application (currently serves Baseline CNN only)
    │   ├── requirements.txt                    # Minimal deployment dependencies (6 packages, outdated/incomplete)
    │   └── utils.py                            # Label loading, Baseline CNN preprocessing & model loader
    ├── images\                                 # Documentation graphics (README badges/icons/banner/GIF)
    │   ├── built.png, does.png, Home-img.png, impact.png, inspo.png,
    │   ├── learn.png, logo.png, oneapi2.png, onednn.png, SmartGarbage.gif
    ├── models\
    │   └── mobilenetv2_best.keras              # Trained MobileNetV2 Keras checkpoint (22.62 MB)
    ├── results\
    │   ├── training_history_mobilenetv2.json   # Stage 1 & Stage 2 training/validation metrics & config
    │   ├── baseline\
    │   │   ├── classification_report.txt       # Baseline sklearn report on Data/Test
    │   │   ├── confusion_matrix.json           # 6x6 matrix + labels
    │   │   ├── confusion_matrix.png            # Heatmap image
    │   │   ├── metrics.json                    # Baseline aggregate + per-class + latency metrics
    │   │   └── predictions.json                # All 343 per-image predictions & probabilities
    │   ├── model_comparison\
    │   │   ├── classification_reports.txt      # Side-by-side sklearn text reports
    │   │   ├── comparison_metrics.json         # Head-to-head JSON metrics
    │   │   ├── comparison_table.csv            # High-level comparison table
    │   │   ├── confusion_matrices.png          # Side-by-side confusion matrix plot
    │   │   ├── per_class_comparison.csv        # Per-class precision/recall/F1 comparison
    │   │   └── summary.md                      # Engineering analysis of CNN vs MobileNetV2
    │   └── verification\
    │       ├── audit_metrics.json              # Verified metrics, environment, SHA256 checksums
    │       ├── audit_report.md                 # Independent Phase 2 verification & zero-leakage report
    │       ├── baseline_predictions.json       # Audited 343 Baseline CNN predictions
    │       ├── confusion_matrices_audit.png    # Audited side-by-side confusion matrices
    │       ├── mobilenetv2_predictions.json    # Audited 343 MobileNetV2 predictions
    │       └── per_class_audit.csv             # TP/FP/FN/Precision/Recall/F1 per class
    ├── src\
    │   ├── audit_verification.py               # Reproducibility & mathematical verification audit script
    │   ├── evaluate_comparison.py              # Fair head-to-head CPU benchmark (Baseline CNN vs MobileNetV2)
    │   └── train_mobilenet.py                  # MobileNetV2 transfer learning & fine-tuning training pipeline
    ├── visualize\                              # 6 sample TrashNet images (512x384 RGB) used in notebook & smoke test
    │   └── cardboard15.jpg, glass6.jpg, metal21.jpg, paper10.jpg, plastic25.jpg, trash91.jpg
    └── weights\
        └── modelnew.h5                         # Original Baseline Custom CNN weights/model (32.60 MB)
```

---

## 3. Important Files and Their Responsibilities

### Active Application & Tests
| File | Responsibility | Status |
|---|---|---|
| `Deployment/app.py` | Streamlit UI: upload via device/URL, confidence threshold slider, Baseline CNN inference, low-confidence warning, sorted probability bars. | Active, modified (uncommitted) |
| `Deployment/utils.py` | `gen_labels()`, `preprocess()` (RGB + LANCZOS 300x300 + `/255.0`), `model_arc()`, `load_baseline_model()`. | Active, modified (uncommitted) |
| `Deployment/requirements.txt` | Lists `streamlit`, `tensorflow`, `keras`, `numpy`, `pillow`, `urllib3`. | Outdated / incomplete for full repo |
| `Labels.txt` | Defines canonical 0–5 label ordering (`cardboard`, `glass`, `metal`, `paper`, `plastic`, `trash`). | Active |
| `test_baseline_smoke.py` | 6 smoke tests verifying `gen_labels()`, Baseline CNN shape/param count (`2,843,910`), RGB/RGBA/grayscale preprocessing, probability sum=1, and `visualize/plastic25.jpg` inference. | Active, passing |

### Training, Evaluation & Audit Scripts
| File | Responsibility | Status |
|---|---|---|
| `evaluate_baseline.py` | Evaluates `weights/modelnew.h5` on all 343 `Data/Test` images and writes `results/baseline/*`. | Completed (untracked) |
| `src/train_mobilenet.py` | Trains MobileNetV2 (80/20 split of `Data/Train`, class weights, augmentation, 2-stage fine-tuning) and saves `models/mobilenetv2_best.keras` + `results/training_history_mobilenetv2.json`. | Completed (untracked) |
| `src/evaluate_comparison.py` | Benchmarks Baseline CNN vs MobileNetV2 on the same 343 `Data/Test` images (warmed up, RAM-preloaded CPU latency) and saves `results/model_comparison/*`. | Completed (untracked) |
| `src/audit_verification.py` | Independent verification audit computing SHA256 checksums, zero-leakage checks, TP/FP/FN verification, and saving `results/verification/*`. | Completed (untracked) |

### Outdated, Experimental, or Reference Files
- **`smart_garbage.ipynb`** *(outdated / legacy)*: Original 2023 Intel oneAPI DevCloud notebook (TF 2.11, Python 3.9). Contains broken paths (`Trash-Classifier-in-Python-using-Tensorflow/...`), a broken import (`import oneDNN as dnn`), deprecated `model.fit_generator()`, and sets `TF_ENABLE_ONEDNN_OPTS=1` *after* importing TensorFlow. Retained only as historical reference.
- **`visualize/`** *(sample asset folder)*: Contains 6 TrashNet images (`512x384`). Note that `visualize/trash91.jpg` is identical in filename and byte size (`36,279` bytes) to `Data/Train/trash/trash91.jpg`, and `visualize/plastic25.jpg` is used by `test_baseline_smoke.py`.
- **`results/baseline/` vs `results/model_comparison/` vs `results/verification/`** *(overlapping evaluation outputs)*: Three successive evaluation passes on `Data/Test` (identical classification metrics; slightly different CPU latency figures).
- **Duplicated baseline CNN & preprocessing definitions**: `model_arc()`/`build_baseline_model()`/`load_baseline_cnn()` and `preprocess()`/`preprocess_cnn()` are copy-pasted across `Deployment/utils.py`, `evaluate_baseline.py`, `src/evaluate_comparison.py`, and `src/audit_verification.py`.

---

## 4. Existing Features and Implementation Status

| Feature | Status | Evidence / Files | Remaining Work |
|---|---|---|---|
| **Image upload (device & URL)** | Completed and working | `Deployment/app.py` (L69–107): `st.file_uploader` (`jpg`, `png`, `jpeg`) & `urllib.request.urlopen` with 8s timeout | Avoid double HTTP fetch during `Image.verify()` on URLs; optional camera input |
| **Image preprocessing** | Completed and working *(Baseline only)* | `Deployment/utils.py` (L44–56): RGB conversion, LANCZOS resize to `(300, 300)`, `/255.0` | Add `(224, 224)` MobileNetV2 preprocessing helper in `Deployment/utils.py` |
| **Model loading** | Completed and working *(Baseline only)* | `Deployment/utils.py` (L85–95), `Deployment/app.py` (L25–27) loads `weights/modelnew.h5` via `@st.cache_resource` | Add `load_mobilenetv2_model()` (loading `models/mobilenetv2_best.keras`) and model switching |
| **Waste classification (6 classes)** | Completed and working *(Baseline only)* | `Deployment/app.py` (L113–120), `Labels.txt` | Switch default production model from Baseline CNN (53.35%) to MobileNetV2 (76.09%) |
| **Prediction output & probabilities** | Completed and working | `Deployment/app.py` (L122, L133–141): `st.info` top label + sorted `st.progress` bars | Show active model name alongside prediction |
| **Confidence threshold & uncertainty alert** | Completed and working | `Deployment/app.py` (L34–46, L125–130): sidebar slider `0.10–0.95` (default `0.60`), `st.warning` below threshold | Optional "Uncertain / Manual Review" label mode or second-best guess display |
| **Disposal recommendations** | **Not implemented** | Absent from `Deployment/app.py` and `Deployment/utils.py` | Create disposal guidance mapping for all 6 classes + uncertain fallback instructions |
| **Streamlit user interface** | **Partially implemented** | `Deployment/app.py` implements single-page upload & prediction + sidebar diagnostics | Add model selector, disposal guidance card, history view, comparison dashboard tab/page |
| **SQLite database integration** | **Not implemented** | No `.db`/`.sqlite` files or `sqlite3` imports anywhere in codebase | Design schema, implement `db.py` / CRUD helper, persist predictions with timestamps & metadata |
| **Prediction history** | **Not implemented** | Absent from `Deployment/app.py` | Build history table/filter UI backed by SQLite (and/or session state) |
| **CSV export** | **Not implemented** *(in app)* | Offline CSVs exist in `results/`, but no `st.download_button` in `Deployment/app.py` | Add CSV export button for prediction history in Streamlit UI |
| **Model evaluation (offline)** | Completed and working | `evaluate_baseline.py`, `src/evaluate_comparison.py`, `src/audit_verification.py` | Re-run/extend if new models or real-world datasets are added |
| **Confusion matrix & classification reports** | Completed and working *(offline)*; **Not implemented** *(in UI)* | Saved in `results/baseline/`, `results/model_comparison/`, `results/verification/` | Surface comparison charts, confusion matrices, and metrics inside Streamlit dashboard |
| **Real-world image evaluation** | **Not implemented** | Only TrashNet `Data/Test` (343) and 6 `visualize/` TrashNet samples exist | Collect non-TrashNet real-world photos, build evaluation script, document domain-shift metrics |
| **Error handling & input validation** | Completed and working | `Deployment/app.py` (L79–106, L143–144), `Deployment/utils.py` (L90–91) | Refactor URL fetch to use single `BytesIO` download; add tests for corrupted uploads/URL errors |

---

## 5. Machine Learning Models

### Model 1: Baseline Custom Sequential CNN *(Currently Active in App)*
- **Checkpoint / Weights:** `weights/modelnew.h5` (`34,186,712` bytes / `32.60 MB`, SHA256: `2b15bc27c370c2a6c38a8c69b60a22eea4d8a86b3b2df28f797db9a3e64ffcae`)
- **Architecture (`Deployment/utils.py` `model_arc()`):**
  - `Conv2D(32, 3x3, padding='same', relu)` → `MaxPooling2D(2)`
  - `Conv2D(64, 3x3, padding='same', relu)` → `MaxPooling2D(2)`
  - `Conv2D(32, 3x3, padding='same', relu)` → `MaxPooling2D(2)`
  - `Flatten()` → `Dense(64, relu)` → `Dropout(0.2)` → `Dense(32, relu)` → `Dropout(0.2)` → `Dense(6, softmax)`
- **Total Parameters:** `2,843,910`
- **Input Dimensions:** `(300, 300, 3)` RGB
- **Preprocessing:** Resize with `LANCZOS` to `300x300`, `float32 / 255.0` → `[0.0, 1.0]`
- **Number of Classes & Order:** `6` — `0: cardboard`, `1: glass`, `2: metal`, `3: paper`, `4: plastic`, `5: trash`
- **Training Approach (`smart_garbage.ipynb`):** Trained for 10 epochs (`batch_size=32`, `steps_per_epoch=2184//32=68`, Adam, sparse categorical cross-entropy). No validation split, no data augmentation, no class weighting. Reached `69.01%` training accuracy at epoch 10.
- **App Usage:** **This is the model `Deployment/app.py` currently loads.**

### Model 2: MobileNetV2 Transfer Learning *(Trained & Audited, NOT Connected to App)*
- **Checkpoint:** `models/mobilenetv2_best.keras` (`23,716,514` bytes / `22.62 MB`, SHA256: `46d4a056d90c31b038424b3d414f66328f96d760dec7ee8b064012e407e63a3f`)
- **Architecture (`src/train_mobilenet.py` `build_mobilenetv2_model()`):**
  - `Input((224, 224, 3))`
  - Built-in augmentation layers (active during training only): `RandomFlip("horizontal")`, `RandomRotation(0.15)`, `RandomZoom(0.15)`, `RandomTranslation(0.1, 0.1)` (`seed=42`)
  - In-graph `Rescaling(scale=1.0/127.5, offset=-1.0)` mapping `[0, 255]` → `[-1.0, 1.0]`
  - ImageNet pre-trained `MobileNetV2(include_top=False, weights="imagenet")` (154 layers)
  - `GlobalAveragePooling2D` → `Dropout(0.3)` → `Dense(128, relu)` → `Dropout(0.2)` → `Dense(6, softmax)`
- **Total Parameters:** `2,422,726`
- **Input Dimensions:** `(224, 224, 3)` RGB
- **Preprocessing:** Resize with `LANCZOS` to `224x224`, `float32` in `[0.0, 255.0]` (do **not** divide by `255.0`, because the `Rescaling` layer is inside the saved `.keras` model).
- **Number of Classes & Order:** `6` — `['cardboard', 'glass', 'metal', 'paper', 'plastic', 'trash']` (explicitly passed via `class_names=labels` from `Labels.txt`).
- **Training & Validation Approach (`src/train_mobilenet.py` + `results/training_history_mobilenetv2.json`):**
  - Deterministic 80/20 split of `Data/Train` (`seed=42`): 1,749 train / 437 validation images; `Data/Test` completely excluded.
  - Balanced class weights: `cardboard: 1.035`, `glass: 0.8758`, `metal: 1.012`, `paper: 0.7229`, `plastic: 0.8552`, `trash: 2.8464`.
  - **Stage 1 (Frozen Backbone, Adam lr=1e-3, max 12 epochs):** Ran 11 epochs (EarlyStopping patience=4); peak `val_accuracy = 89.70%` / best `val_loss = 0.3265` at epoch 7.
  - **Stage 2 (Unfroze top 30 backbone layers `124..154` with `BatchNormalization` kept frozen, Adam lr=1e-5, max 8 epochs):** Ran 5 epochs; best `val_loss = 0.3152` (`val_accuracy = 89.02%`) at epoch 1.
- **App Usage:** **Not currently loaded by `Deployment/app.py`.**

---

## 6. Dataset Details

- **Location:** `C:\smart-waste-segregation\Smart-Garbage-Segregation\Data\` (`Train/` and `Test/`)
- **Image Format & Integrity:** Inspected all files programmatically via `PIL.Image.verify()` on 2026-11-29. **All 2,529 files are valid `.jpg` images; 0 unreadable/corrupted files and 0 misplaced non-directory files.**
- **Validation Data:** No separate `Data/Val` folder exists on disk. `src/train_mobilenet.py` generates a deterministic 20% validation split (`437` images, `seed=42`) from `Data/Train`.
- **Real-World Test Images:** **None exist.** Both `Data/Test` and the 6 images in `visualize/` are standard TrashNet images (note `visualize/trash91.jpg` duplicates `Data/Train/trash/trash91.jpg`).

| Category | Train Count | Test Count | Total | Train Share |
|---|---:|---:|---:|---:|
| `cardboard` | 352 | 51 | 403 | 16.1% |
| `glass` | 416 | 85 | 501 | 19.0% |
| `metal` | 360 | 50 | 410 | 16.5% |
| `paper` | 504 | 90 | 594 | 23.1% |
| `plastic` | 426 | 58 | 484 | 19.5% |
| `trash` | 128 | 9 | 137 | 5.9% |
| **Total** | **2,186** | **343** | **2,529** | **100.0%** |

*(Note: `smart_garbage.ipynb` outputs from 2023 showed 2,184 Train and 351 Test images; the current repository on disk has 2,186 Train and 343 Test images.)*

---

## 7. Existing Evaluation Results

All saved evaluations test both models on the exact same **343 held-out images** in `Data/Test` (`results/verification/audit_metrics.json`, `results/model_comparison/comparison_metrics.json`):

### Overall Comparison
| Metric | Baseline Custom CNN | MobileNetV2 Transfer Learning | Delta |
|---|---:|---:|---:|
| **Test Accuracy** | 53.35% (183/343) | **76.09% (261/343)** | **+22.74%** |
| **Macro Precision** | 46.07% | **70.33%** | **+24.26%** |
| **Macro Recall** | 43.92% | **75.46%** | **+31.54%** |
| **Macro F1-Score** | 44.16% | **69.78%** | **+25.62%** |
| **Weighted Precision** | 53.38% | **80.41%** | **+27.03%** |
| **Weighted F1-Score** | 52.25% | **76.80%** | **+24.55%** |
| **Mean CPU Latency (comparison / audit)** | **101.12 / 103.61 ms** | 113.68 / 115.49 ms | +12.56 / +11.88 ms |
| **Disk Size** | 32.60 MB | **22.62 MB** | **-9.98 MB (-30.6%)** |
| **Parameters** | 2,843,910 | **2,422,726** | **-421,184 (-14.8%)** |

### Per-Class Breakdown (`results/verification/per_class_audit.csv`)
| Category | Support | CNN Precision | CNN Recall | CNN F1 | MobileNetV2 Precision | MobileNetV2 Recall | MobileNetV2 F1 | F1 Delta |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `cardboard` | 51 | 84.1% | 72.5% | 77.9% | 90.7% | 96.1% | **93.3%** | +15.4% |
| `glass` | 85 | 51.4% | 42.4% | 46.5% | 88.6% | 72.9% | **80.0%** | +33.6% |
| `metal` | 50 | 40.9% | 36.0% | 38.3% | 64.4% | 94.0% | **76.4%** | +38.1% |
| `paper` | 90 | 56.4% | 83.3% | 67.3% | 90.0% | 80.0% | **84.7%** | +17.4% |
| `plastic` | 58 | 43.6% | 29.3% | 35.0% | 67.6% | 43.1% | **52.6%** | +17.6% |
| `trash` | 9 | 0.0% | 0.0% | 0.0% | 20.7% | 66.7% | **31.6%** | +31.6% |

### Key Error Patterns Observed in Confusion Matrices
- **Baseline CNN** failed to classify a single `trash` image correctly (`0/9`, 0.00% recall) and severely underperformed on `plastic` (29.3% recall) and `metal` (36.0% recall).
- **MobileNetV2** improved every single category, jumping `trash` recall from 0/9 to 6/9 (66.7%), though `trash` has high false positives (23 non-trash images—12 `plastic` and 10 `paper`—predicted as `trash`, giving 20.7% precision), and `plastic` remains the hardest category (43.1% recall, often confused with `trash`, `metal`, and `glass`).

---

## 8. Streamlit Application Status

- **File:** `Deployment/app.py` (146 lines)
- **Startup Verification:** Executed via Streamlit `AppTest` using `C:\smart-waste-segregation\.venv\Scripts\python.exe` on 2026-11-29 — **loads with 0 exceptions and 0 runtime errors**.
- **What Currently Works:**
  - Page config (`"Smart Waste Segregation"`), centered layout, banner header (using external URLs).
  - Sidebar (`Settings & Diagnostics`) showing `"Baseline CNN (Custom Sequential)"`, a `"Confidence Warning Threshold"` slider (`0.10`–`0.95`, default `0.60`), and an informational note explaining uncalibrated softmax scores.
  - Image upload via local device (`jpg`/`png`/`jpeg`) with `PIL.Image.verify()` validation, and via image URL with 8s timeout and error handling.
  - Single-image inference using cached `weights/modelnew.h5` (Baseline CNN), displaying predicted class, top confidence %, low-confidence warning banner if `< threshold`, and sorted 6-class probability bars inside an expander.
- **What Is Missing in the App:**
  - MobileNetV2 (`models/mobilenetv2_best.keras`) is not available or selectable.
  - No waste disposal recommendations / recycling bin guidance.
  - No SQLite logging, prediction history table, or CSV download.
  - No model comparison or evaluation dashboard view.

---

## 9. Database and Dashboard Status

- **SQLite Database:** **Not implemented.** There are no `.db`/`.sqlite` files, no `sqlite3` or ORM code, and no schema definitions anywhere in the project.
- **Prediction History:** **Not implemented.** Neither persistent storage nor `st.session_state` history tracking exists.
- **CSV Export:** **Not implemented** in the Streamlit app (only offline evaluation CSVs exist in `results/`).
- **Comparison Dashboard:** **Not implemented** in the Streamlit app. The comparison artifacts (`comparison_metrics.json`, `comparison_table.csv`, `per_class_comparison.csv`, `confusion_matrices.png`, `audit_report.md`) currently live only as static files under `results/`.

---

## 10. Git Status and Development History

- **Remote:** `origin` → `https://github.com/raison024/Smart-Garbage-Segregation`
- **Branches:**
  - `* feature/model-comparison` → `faad89b` (current HEAD)
  - `main` → `faad89b` (`[origin/main]`)
- **Tags:** `Website` (`73e8a7f`)
- **Commit History Milestones (73 total commits, all from March 2023):**
  - `f662bbf` (2023-03-16, `melbinmartin`): Initial repository creation.
  - `2023-03-16` to `2023-03-17` (`Raison` / `Raison Sabu`): Uploaded notebook, dataset, `weights/model.h5` replaced by `weights/modelnew.h5` (`5a831e2`), Streamlit deployment files (`Deployment/app.py`, `utils.py`, `requirements.txt`), tagged `Website` (`73e8a7f`), and README updates (`faad89b`).
- **Current Working Tree Status (`git status`):** All 2026-10-12 recovery/ML improvements are **uncommitted** on branch `feature/model-comparison`:
  - **Modified (3 tracked files):**
    - `Deployment/app.py` (+151 / -? lines refactored, total diff 266 insertions, 85 deletions across the 3 files)
    - `Deployment/utils.py`
    - `README.md`
  - **Untracked (6 items):**
    - `.gitignore`
    - `evaluate_baseline.py`
    - `test_baseline_smoke.py`
    - `models/` (`mobilenetv2_best.keras`)
    - `results/` (`baseline/`, `model_comparison/`, `verification/`, `training_history_mobilenetv2.json`)
    - `src/` (`train_mobilenet.py`, `evaluate_comparison.py`, `audit_verification.py`)

---

## 11. Dependencies and How to Run the Project

### Python Environment & Virtual Environment
- **Virtual Environment Location:** `C:\smart-waste-segregation\.venv` (**one directory above** the repository root, NOT inside `Smart-Garbage-Segregation\.venv`).
- **Python Version:** `3.12.4`
- **Key Packages Installed in `.venv`:**
  - `tensorflow==2.21.0`, `keras==3.15.1`
  - `streamlit==1.65.0`
  - `numpy==2.5.4`, `pandas==3.0.6`, `pillow==12.3.0`
  - `scikit-learn==1.9.1`, `scipy==1.18.1`, `matplotlib==3.11.2`
  - `sqlite3` (Python standard library)
  - *Missing from `.venv`:* `pytest` (installed in global Python 3.12, not in `.venv`).
- **`Deployment/requirements.txt` Gap:** Only lists `streamlit`, `tensorflow`, `keras`, `numpy`, `pillow`, `urllib3`. It is missing `scikit-learn`, `matplotlib`, `pandas`, and `pytest`.

### How to Run (from `C:\smart-waste-segregation\Smart-Garbage-Segregation`)
1. **Activate the virtual environment** (note `..\.venv` path):
   ```powershell
   ..\.venv\Scripts\Activate.ps1
   ```
2. **Run smoke tests** (verified on 2026-11-29: **6/6 passed**):
   ```powershell
   python test_baseline_smoke.py
   ```
   *(Note: `python -m pytest test_baseline_smoke.py` fails in `.venv` because `pytest` is not installed there.)*
3. **Run the Streamlit web app**:
   ```powershell
   streamlit run Deployment/app.py
   ```
4. **Re-run offline evaluations / comparison / audit**:
   ```powershell
   python evaluate_baseline.py
   python src/evaluate_comparison.py
   python src/audit_verification.py
   ```

---

## 12. Bugs, Errors and Technical Issues

1. **Production App Uses the Worse Model:** `Deployment/app.py` still loads `weights/modelnew.h5` (53.35% accuracy, 0% trash recall) instead of `models/mobilenetv2_best.keras` (76.09% accuracy, 66.67% trash recall).
2. **Virtual Environment Path Mismatch in `README.md`:** `README.md` line 222 instructs running `.\.venv\Scripts\Activate.ps1`, which fails inside `Smart-Garbage-Segregation\` because `.venv` sits in the parent directory (`..\.venv\Scripts\Activate.ps1`).
3. **Incomplete `Deployment/requirements.txt`:** Missing `scikit-learn` and `matplotlib` (needed by `evaluate_baseline.py` and `src/*.py`), while unnecessarily listing `urllib3` (app uses stdlib `urllib.request`).
4. **URL Image Upload Performs Double Network Request (`Deployment/app.py` L96–100):** Opens the remote URL twice (once for `image.verify()`, then opens a second HTTP connection to reload) instead of buffering bytes in `io.BytesIO`.
5. **External Banner Images Break Offline (`Deployment/app.py` L52, L55):** Header HTML fetches `postimg.cc` and `flaticon.com` (the latter with `width: 0px`) even though local assets exist in `images/`.
6. **Code Duplication Across 4 Files:** Baseline CNN construction and preprocessing are duplicated in `Deployment/utils.py`, `evaluate_baseline.py`, `src/evaluate_comparison.py`, and `src/audit_verification.py`.
7. **Keras 3 Deprecation Warning:** Passing `input_shape=(300, 300, 3)` directly to `Conv2D` in `Deployment/utils.py` L64 (and evaluation scripts) triggers a Keras `UserWarning` on every load.
8. **Missing `pytest` in `.venv` & Zero App/MobileNetV2 Test Coverage:** Only `test_baseline_smoke.py` exists, testing only Baseline CNN utilities.
9. **MobileNetV2 Class Precision/Recall Trade-off:** Due to high `trash` class weight (`2.8464`), MobileNetV2 predicts 29 items as `trash` when only 9 exist (`20.7%` precision), and `plastic` recall is `43.1%`. Confidence-aware thresholding and disposal disclaimers help mitigate this in UX.
10. **Uncommitted Work & Large Untracked Artifacts:** `models/mobilenetv2_best.keras` (22.62 MB) and all Phase 1–2 code/results sit uncommitted on `feature/model-comparison` (note `weights/modelnew.h5` is already tracked in Git, and `models/` is not in `.gitignore`).

---

## 13. Completed Work

- Dataset verification (`2,186` Train / `343` Test valid `.jpg` images across 6 classes, `Labels.txt`).
- Baseline CNN refactoring (`Deployment/utils.py`), Streamlit error handling & confidence-threshold UI (`Deployment/app.py`), and passing smoke tests (`test_baseline_smoke.py` — 6/6 tests pass).
- Baseline CNN full test-set evaluation (`evaluate_baseline.py` → `results/baseline/`).
- MobileNetV2 transfer learning & 2-stage fine-tuning pipeline (`src/train_mobilenet.py` → `models/mobilenetv2_best.keras`, `results/training_history_mobilenetv2.json`).
- Fair head-to-head CPU benchmark (`src/evaluate_comparison.py` → `results/model_comparison/`).
- Independent Phase 2 reproducibility, checksum, and zero-leakage audit (`src/audit_verification.py` → `results/verification/`).

---

## 14. Incomplete Work

- **Not Started:**
  - Integrating `models/mobilenetv2_best.keras` into `Deployment/utils.py` and `Deployment/app.py`.
  - Disposal recommendations / recycling instructions per category (plus uncertain-prediction fallback advice).
  - SQLite database integration for logging predictions.
  - Prediction history view and CSV export (`st.download_button`) in the Streamlit UI.
  - Interactive Model Comparison & Evaluation Dashboard inside Streamlit.
  - Real-world (non-TrashNet) image collection and evaluation.
  - Tests covering MobileNetV2 inference, disposal logic, database persistence, and Streamlit UI flows.
- **Started / Partial:**
  - `Deployment/app.py` UI (single-image Baseline CNN prediction + confidence slider finished; multi-feature assistant UI not built yet).
  - Git branching/documentation (`feature/model-comparison` has uncommitted work; `Deployment/requirements.txt` and `README.md` need updates as features are added).

---

## 15. Remaining Development Roadmap

1. **Phase 3 — Model Integration & Disposal Intelligence (`Deployment/utils.py`, `Deployment/app.py`):**
   - Add MobileNetV2 loading and `(224, 224)` preprocessing to `Deployment/utils.py`, make MobileNetV2 the default model, and optionally allow switching between MobileNetV2 and Baseline CNN in the sidebar.
   - Add structured, accurate disposal recommendations for all 6 classes (preparation steps, bin guidance, and fallback guidance when confidence `< threshold`).
   - Fix the double-fetch URL bug with `io.BytesIO` and replace `Conv2D(input_shape=...)` with `Input(shape=...)` where appropriate (without altering `weights/modelnew.h5` layer naming compatibility).
2. **Phase 4 — SQLite Persistence, Prediction History & CSV Export:**
   - Create a lightweight SQLite module (e.g., `Deployment/db.py` storing `predictions.db` in an ignored data path) to record timestamp, image source/name, model used, predicted class, confidence, uncertain flag, and user notes/feedback.
   - Add a **Prediction History** view in Streamlit with filtering and a **Download CSV** button.
3. **Phase 5 — Interactive Comparison Dashboard in Streamlit:**
   - Add a multi-tab or multi-page **Model Comparison & Evaluation** view surfacing metrics from `results/model_comparison/comparison_metrics.json`, `per_class_comparison.csv`, `confusion_matrices.png`, and `results/training_history_mobilenetv2.json` charts.
4. **Phase 6 — Real-World Image Evaluation & Automated Testing:**
   - Collect a small real-world evaluation set (phone/web photos outside TrashNet), run an evaluation script comparing Baseline CNN vs MobileNetV2 under domain shift, and document limitations.
   - Expand tests (MobileNetV2 smoke test, preprocessing, disposal lookup, SQLite CRUD, Streamlit `AppTest` prediction flow), update `Deployment/requirements.txt` and `README.md`, and commit cleanly to `feature/model-comparison`.

---

## 16. Recommended Next Step

**Integrate `models/mobilenetv2_best.keras` into `Deployment/utils.py` and `Deployment/app.py` (with MobileNetV2 as the default model and optional Baseline CNN toggle in the sidebar) alongside 6-class waste disposal recommendations.**

Why this is the immediate next step:
1. The better model (`models/mobilenetv2_best.keras`, **76.09% accuracy** vs **53.35%**) is already trained, saved, and audited—only the Streamlit app hasn't been wired to it yet.
2. Disposal recommendations depend directly on the predicted category and confidence threshold (`top_conf < conf_threshold`), so finalizing the active inference pipeline + disposal output prepares the exact payload needed before building SQLite logging and prediction history in the step right after.
