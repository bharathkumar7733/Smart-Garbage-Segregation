# Safe Integration Report — Smart Waste Segregation Assistant

**Repository:** `C:\smart-waste-segregation\Smart-Garbage-Segregation`  
**Source Package Integrated:** `C:\Users\chapp\Downloads\smart-waste-upgrade.zip` *(with corrections from `CLAUDE_UPGRADE_REVIEW.md`)*  
**Date:** 2026-11-29

---

## 1. Git Branch and Status

- **Current Branch:** `feature/realwaste-integration` (branched cleanly from `main` at `3c13c72`)
- **Remote / Commits / Stashes:** No commits, resets, stashes, or pushes were made. `main` (`3c13c72`) remains completely untouched.
- **Working Tree Status (`git status -s`):**
  - **Modified (6 tracked files):** `.gitignore`, `Deployment/app.py`, `Deployment/requirements.txt`, `Deployment/utils.py`, `README.md`, `src/train_mobilenet.py`
  - **Untracked / New:** `CLAUDE_UPGRADE_REVIEW.md`, `SAFE_INTEGRATION_REPORT.md`, `Deployment/disposal.py`, `Deployment/history.py`, `Deployment/inference.py`, `docs/ORIGINAL_README.md`, `requirements-dev.txt`, `results/evaluation/`, `src/common.py`, `src/evaluate_models.py`, `src/prepare_realwaste.py`, `tests/test_core.py`
- **History DB Isolation Verified:** Neither `history/` nor `history/predictions.db` exists in the repository after tests.

---

## 2. Files Added, Modified and Replaced

### Added Files
- `Deployment/disposal.py` — India SWM Rules, 2026 four-stream disposal advice (`wet`, `dry`, `sanitary`, `special care`) for all 6 classes plus `UNCERTAIN_STEPS` and edge-case cautions (ceramics/Pyrex, thermal receipts, multi-layer plastic films, aerosol cans, wet/soiled recyclables).
- `Deployment/history.py` — SQLite persistence (`history/predictions.db`, `predictions` table), call-time DB resolution (`WASTE_HISTORY_DB` override for test isolation), and CSV export escaping `=`, `+`, `-`, `@`, `\t`, and `\r`.
- `Deployment/inference.py` — Explicit model discovery (`discover_models`, `find_model`), validation-threshold JSON lookup (`load_validation_threshold`), EXIF-consistent preprocessing (`open_image_path`, `open_image`, `preprocess_mobilenet`, `preprocess_baseline`), SSRF protection (`check_public_url`), and safe URL downloading (`fetch_image_bytes` catching `(OSError, http.client.HTTPException, ValueError)`).
- `docs/ORIGINAL_README.md` — Original 2023 project README extracted cleanly from commit `3c13c72` (excluding the 2026-10-12 addendum, with `../images/` relative links).
- `requirements-dev.txt` — Includes `-r Deployment/requirements.txt`, `scikit-learn`, `matplotlib`, and `pytest`.
- `src/common.py` — Shared deterministic stratified split builder (`build_splits_with_report`, `build_splits`), cross-class MD5 conflict detection, perceptual fingerprinting (`dHash` + thumbnail), validation threshold selector (`select_validation_threshold`), and evaluation metrics (`compute_metrics`).
- `src/prepare_realwaste.py` — RealWaste filtering (`CLASS_MAP`), image readability checks (`Image.verify()` + `exif_transpose()`), exact MD5 and perceptual-hash near-duplicate detection against TrashNet and within RealWaste, and cluster-grouped 70/15/15 splitting.
- `src/evaluate_models.py` — Unified evaluation script running all discovered models separately on `Data/Test` (and `Data/RealWaste/test` when present), writing outputs exclusively to `results/evaluation/`.
- `tests/test_core.py` — 21 unit, integration, dataset-split, RealWaste preparation, model inference, and isolated Streamlit `AppTest` test items.
- `results/evaluation/` — Baseline evaluation of existing checkpoints on `Data/Test` (`metrics.json`, `summary.csv`, `predictions_*.csv`, `confusion_*.png`).

### Replaced / Modified Files
- `.gitignore` — Added `Data/RealWaste/`, `realwaste*.zip`, `history/`, and `.pytest_cache/`.
- `Deployment/app.py` — Replaced with 3-page Streamlit app (`Classify`, `History`, `Dashboard`) incorporating explicit model selection, validation-threshold loading, cached web-link downloads, SWM 2026 disposal guidance, SQLite history, and dashboard charts.
- `Deployment/requirements.txt` — Updated to `tensorflow==2.21.0`, `keras==3.15.1`, `streamlit==1.65.0`, `numpy`, `pandas`, `pillow`.
- `Deployment/utils.py` — Preserved `gen_labels()`, `model_arc()`, and `load_baseline_model()` intact for `test_baseline_smoke.py` and baseline evaluation, while adding `ImageOps.exif_transpose()` inside `preprocess()`.
- `README.md` — Updated with full credit to original authors **Raison Sabu** and **Melbin Martin**, accurate `..\.venv` instructions, optional RealWaste workflow, explicit model selection behavior, and test commands.
- `src/train_mobilenet.py` — Replaced faulty `image_dataset_from_directory` split with deterministic stratified splitting (`common.build_splits_with_report`), consistent EXIF-corrected Pillow `LANCZOS` loading (`tf.numpy_function`), and validation-only threshold selection (`select_validation_threshold`).

---

## 3. Preserved Model Checkpoints and Results

All pre-existing models, datasets, and historical evaluations remain **100% unmodified**:
- **Checkpoints preserved:** `weights/modelnew.h5` (32.60 MB), `models/mobilenetv2_best.keras` (22.62 MB)
- **Historical evaluation artifacts preserved:** `results/baseline/*`, `results/model_comparison/*`, `results/verification/*`, `results/training_history_mobilenetv2.json`
- **Datasets preserved:** `Data/Train/` (2,186 `.jpg`), `Data/Test/` (343 `.jpg`), `Labels.txt`, `visualize/` (6 `.jpg`)
- **Existing tests/scripts preserved:** `test_baseline_smoke.py`, `evaluate_baseline.py`, `src/evaluate_comparison.py`, `src/audit_verification.py`, `smart_garbage.ipynb`, `PROJECT_RECOVERY_REPORT.md`

### New `results/evaluation/` Baseline Evaluation on `Data/Test` (343 Images, Separate from Historical Folders)
Ran `src/evaluate_models.py` on existing checkpoints before any RealWaste preparation or retraining (`Data/RealWaste/test` not yet present):

| Model | Test Set | Samples | Accuracy | Macro Precision | Macro Recall | Macro F1 | Weighted F1 | Median Latency | File Size |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `MobileNetV2 (original)` (`mobilenetv2_best.keras`) | TrashNet test | 343 | **76.09%** | 70.33% | 75.46% | **69.78%** | 76.80% | 149.53 ms | 22.62 MB |
| `Baseline Custom CNN (original)` (`modelnew.h5`) | TrashNet test | 343 | **53.35%** | 46.07% | 43.92% | **44.16%** | 52.25% | 120.44 ms | 32.60 MB |

Per-class metrics (`results/evaluation/metrics.json`):
- **MobileNetV2 (original):** `cardboard` F1 93.33% (n=51), `glass` F1 80.00% (n=85), `metal` F1 76.42% (n=50), `paper` F1 84.71% (n=90), `plastic` F1 52.63% (n=58), `trash` F1 31.58% (n=9, precision 20.69%, recall 66.67%).
- **Baseline Custom CNN (original):** `cardboard` F1 77.89% (n=51), `glass` F1 46.45% (n=85), `metal` F1 38.30% (n=50), `paper` F1 67.26% (n=90), `plastic` F1 35.05% (n=58), `trash` F1 0.00% (n=9).

---

## 4. Validation Split Correction

- **Previous Bug:** The original `src/train_mobilenet.py` used `image_dataset_from_directory(..., shuffle=True, seed=42)` for `training` and `shuffle=False` for `validation`. That placed `309 plastic + 128 trash` (`437` images) in validation with **340 overlapping images** also present in training.
- **Correction Applied (`src/common.py` `build_splits_with_report`):**
  - Uses deterministic `sklearn.model_selection.train_test_split(..., test_size=0.2, random_state=42, stratify=...)` on `Data/Train` after excluding the 6 unresolved cross-class duplicate files (`2,186 - 6 = 2,180` images).
  - Enforces **zero path overlap** and **zero MD5 content overlap** between train and validation.
  - Strictly excludes `Data/Test` and `Data/RealWaste/test`.
- **Verified Stratified Split Counts (`1,744` train / `436` val):**
  - `cardboard`: 282 train / 70 val
  - `glass`: 330 train / 83 val
  - `metal`: 287 train / 72 val
  - `paper`: 403 train / 101 val
  - `plastic`: 339 train / 85 val
  - `trash`: 103 train / 25 val

---

## 5. Duplicate Detection Findings (`Data/Train` Investigation)

Inspection of `Data/Train` (2,186 images) and `Data/Test` (343 images) found **0 exact MD5 overlap between `Data/Train` and `Data/Test`**, and **3 exact MD5 duplicate pairs inside `Data/Train` spanning conflicting class labels** (all `512x384` RGB):

| MD5 Hash | File 1 (Label) | File 2 (Label) | Visual Inspection & Recommended Handling |
|---|---|---|---|
| `70df08c3ce6d55e25df4edbbe45e5fe3` | `Data/Train/glass/glass115.jpg` (`glass`, 8,672 B) | `Data/Train/metal/metal91.jpg` (`metal`, 8,672 B) | Top-down view of a clear glass bottle/jar neck. `metal91.jpg` appears mislabeled; recommend manual review and deleting `metal91.jpg` after verification. |
| `a2236bc6f8eae80bf7d6c5f259df8760` | `Data/Train/glass/glass176.jpg` (`glass`, 16,192 B) | `Data/Train/plastic/plastic152.jpg` (`plastic`, 16,192 B) | Close-up side view of a ridged clear plastic bottle with label. `glass176.jpg` appears mislabeled; recommend manual review and deleting `glass176.jpg` after verification. |
| `e52ec9a8f6089b5780728b148c9f795e` | `Data/Train/glass/glass389.jpg` (`glass`, 15,420 B) | `Data/Train/plastic/plastic332.jpg` (`plastic`, 15,420 B) | Diagonal view of a clear glass bottle base/body with barcode label and thick glass punt. `plastic332.jpg` appears mislabeled; recommend manual review and deleting `plastic332.jpg` after verification. |

- **Current Handling:** None of the 6 files were modified or deleted. `common.build_splits_with_report()` automatically excludes all 6 files from both training and validation splits until manually reviewed.
- **Near-Duplicates in `Data/Train`:** A perceptual check (`dHash <= 4` and `16x16` grayscale MAE `<= 10.0`) also found 28 same-class near-duplicate pairs (e.g., `paper277`/`paper54`, `glass15`/`glass3`).

---

## 6. Confidence Threshold Implementation

- **Validation-Only Selection (`src/common.py` `select_validation_threshold` & `src/train_mobilenet.py`):**
  - Evaluates `THRESHOLDS = (0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90)` strictly on `val_ds` (never `Data/Test` or `RealWaste/test`).
  - Selects the lowest threshold meeting `accepted_accuracy >= 0.85` and `coverage >= 0.50` (falling back to highest `accepted_accuracy` with `coverage >= 0.30`), saving `validation.selected_threshold` and `validation.thresholds` into `results/training_history_<model_key>.json`.
- **Streamlit Integration (`Deployment/inference.py` + `Deployment/app.py`):**
  - Removed the hardcoded `0.70` slider default.
  - `load_validation_threshold(model_key, RESULTS_DIR)` loads the active model's validation-selected threshold and displays its validation coverage and accepted accuracy in the sidebar.
  - Because `models/mobilenetv2_best.keras` and `weights/modelnew.h5` do not have clean validation threshold records (`mobilenetv2_best` used the faulty legacy split), the app transparently defaults to `0.60` (`FALLBACK_THRESHOLD`) with an explicit sidebar explanation until `mobilenetv2_trashnet_v2` or `mobilenetv2_combined` is trained.

---

## 7. Dataset Preparation Changes (`src/prepare_realwaste.py`)

- **Class Mapping:** Maps `cardboard`, `glass`, `metal`, `paper`, `plastic`, and `miscellaneous trash` → `trash`; ignores `Food Organics`, `Textile Trash`, and `Vegetation` and logs ignored directory names.
- **Image Readability Validation:** Verifies every image via `PIL.Image.verify()` + `ImageOps.exif_transpose()` + RGB load before copying (`skipped_corrupt` logged).
- **Exact + Perceptual Deduplication:** Checks both raw MD5 and perceptual fingerprints (`dHash <= 4` + `16x16` RGB MAE `<= 10.0`, with strict `<= 1.0` MAE for uniform flat images) against `Data/Train`, `Data/Test`, and within RealWaste. Excludes cross-class near-duplicate conflicts.
- **Cluster-Grouped 70/15/15 Splitting:** Groups intra-class near-duplicates using Union-Find (`cluster_id`) and splits **entire clusters** into `train` (~70%), `val` (~15%), and `test` (~15%) so related photos cannot leak across splits. Records `split,label,file,md5,dhash,cluster_id` in `Data/RealWaste/manifest.csv` and summary counts in `Data/RealWaste/prep_report.json`.
- **Consistent EXIF Handling:** `ImageOps.exif_transpose()` is now applied uniformly across `src/prepare_realwaste.py`, `src/train_mobilenet.py` (`tf.numpy_function` using `open_image_path` + `preprocess_mobilenet`), `src/evaluate_models.py`, `Deployment/inference.py`, and `Deployment/utils.py`.

---

## 8. Application Features Integrated (`Deployment/`)

- **Explicit Model Selector (`Classify` sidebar):** Lists all available models (`mobilenetv2_trashnet_v2.keras`, `mobilenetv2_best.keras`, `mobilenetv2_combined.keras`, `Baseline Custom CNN`), defaulting to `mobilenetv2_trashnet_v2` if trained, else `mobilenetv2_best`. Never auto-selects `mobilenetv2_combined.keras` ahead of TrashNet checkpoints, and warns if `mobilenetv2_combined` has not yet been evaluated in `results/evaluation/metrics.json`.
- **Cached Web-Link Downloads & HTTP Safety:** `st.session_state["url_cache"]` prevents re-downloading remote URLs on slider reruns (with an explicit `Refresh link` button); `fetch_image_bytes` validates public global IPs, redirects, 10 MB cap, and catches `http.client.HTTPException`, `OSError`, and `ValueError`.
- **Upload / Camera / Web-Link Classification & Disposal Advice:** Displays sorted class probabilities, low-confidence warning below threshold (`UNCERTAIN_STEPS`), or SWM Rules, 2026 disposal guidance (`get_guidance`). Session prediction state is keyed by `(model_key, image_id)`.
- **SQLite Prediction History & CSV Export (`History`):** Logs predictions to `history/predictions.db`, filters by category, displays `confidence (%)` and `threshold (%)` consistently, charts category counts, exports formula-safe CSVs, and guards `Delete all`.
- **Comparison Dashboard (`Dashboard`):** Loads `results/evaluation/metrics.json` (with fallback to `audit_metrics.json` and `comparison_metrics.json`), compares models strictly within the same test set, and renders summary metrics, per-class bar charts, confusion matrices, and threshold sensitivity tables.

---

## 9. Test Outcomes

| Execution Environment | Command | Passed | Failed | Skipped | Notes |
|---|---|---:|---:|---:|---|
| Project `.venv` (`Python 3.12.4`, `TF 2.21.0`, `Streamlit 1.65.0`) | `python test_baseline_smoke.py` | **6** | 0 | 0 | Verified `utils.py`, `Labels.txt`, `weights/modelnew.h5` (Baseline CNN), RGB/RGBA/grayscale preprocessing, and `visualize/plastic25.jpg` inference (requires TensorFlow). |
| Project `.venv` (`Streamlit 1.65.0`) | `verify_venv_app.py` (`AppTest`) | **3 pages** | 0 | 0 | Verified `Classify` (model selectbox `['MobileNetV2 (original)', 'Baseline Custom CNN (original)']`, fallback threshold `0.6`), `History` (isolated `WASTE_HISTORY_DB`), and `Dashboard` (`results/evaluation/metrics.json`) with 0 exceptions (requires TensorFlow + Streamlit). |
| Project `.venv` | `python -m pytest ...` | — | **Error** | — | **Unresolved dependency in `.venv`:** `No module named pytest` (`pytest` is listed in `requirements-dev.txt` but not yet installed inside `.venv`). |
| Global Python (`Python 3.12.4`, `pytest 9.1.0`, `TF 2.21.0`, `Streamlit 1.55.0`) | `python -m pytest tests test_baseline_smoke.py -v` | **27** | 0 | 0 | All 21 items in `tests/test_core.py` + 6 items in `test_baseline_smoke.py` passed (including TensorFlow `test_saved_model_predicts_six_classes` on `mobilenetv2_best.keras` and 3 Streamlit `AppTest` page tests using temp SQLite DB). |

*Note on test scope:* No real model retraining or RealWaste dataset preparation was executed (per strict stop conditions). `test_prepare_realwaste_filters_validates_and_groups_near_duplicates` tests synthetic patterned images and near-duplicates, and `test_fetch_image_handles_http_exception` mocks `urllib.request.build_opener`.

---

## 10. Remaining Issues

1. **`pytest` not installed in `C:\smart-waste-segregation\.venv`:** `pip install -r requirements-dev.txt` is needed inside `.venv` so `python -m pytest tests test_baseline_smoke.py -v` runs directly from the virtual environment.
2. **RealWaste dataset not yet downloaded/prepared:** `Data/RealWaste` does not exist yet; evaluation on `Data/RealWaste/test` and training of `mobilenetv2_trashnet_v2` / `mobilenetv2_combined` await user approval.
3. **3 Cross-Class Duplicate Pairs in `Data/Train` Pending Human Review:** Currently excluded automatically by `common.build_splits_with_report()`; the incorrect copy in each pair (`metal91.jpg`, `glass176.jpg`, `plastic332.jpg`) has not been removed pending user confirmation.
4. **28 Same-Class Near-Duplicate Pairs in `Data/Train`:** Currently `build_splits_with_report()` prevents exact MD5 leakage across train/val, whereas same-class near-duplicates in TrashNet `Data/Train` are not yet cluster-grouped during the 80/20 split.
5. **No End-to-End `Classify` Button Click Test in `tests/test_core.py`:** `test_app_pages_open_isolated_db` verifies page rendering in `AppTest`, while full UI upload + button click + SQLite write in `AppTest` can be added as an optional extra test.

---

## 11. Exact Commands Required for the Next Stage

Wait until you review/approve before running dataset preparation and retraining. From `C:\smart-waste-segregation\Smart-Garbage-Segregation`:

```powershell
# 1. Activate the virtual environment and install pytest in .venv
..\.venv\Scripts\Activate.ps1
pip install -r requirements-dev.txt

# 2. Verify tests inside .venv
python -m pytest tests test_baseline_smoke.py -v

# 3. Train fixed-split TrashNet MobileNetV2 (creates models/mobilenetv2_trashnet_v2.keras)
python src/train_mobilenet.py --data trashnet

# 4. (Optional, after manually downloading and extracting RealWaste)
#    Prepare Data/RealWaste with readability, exact/near-dup filtering, and cluster splitting
python src/prepare_realwaste.py "C:\path\to\extracted\RealWaste"

# 5. Evaluate existing MobileNetV2 (original) + TrashNet v2 on Data/Test & Data/RealWaste/test BEFORE training combined
python src/evaluate_models.py

# 6. Train combined TrashNet + RealWaste MobileNetV2 (creates models/mobilenetv2_combined.keras)
python src/train_mobilenet.py --data combined

# 7. Re-evaluate all models side-by-side on both test sets
python src/evaluate_models.py

# 8. Launch the Streamlit application locally when ready
streamlit run Deployment/app.py
```
