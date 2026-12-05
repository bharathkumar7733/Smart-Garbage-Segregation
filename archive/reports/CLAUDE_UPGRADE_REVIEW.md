# Code Review: `smart-waste-upgrade.zip` vs. Existing Smart Waste Segregation Project

**Reviewed ZIP:** `C:\Users\chapp\Downloads\smart-waste-upgrade.zip` *(inspected in-memory only; NOT extracted)*  
**Existing Repository:** `C:\smart-waste-segregation\Smart-Garbage-Segregation`  
**Git Status at Review:** Branch `main` (`3c13c72`), clean working tree, tracking `origin/main` (`https://github.com/bharathkumar7733/Smart-Garbage-Segregation.git`)  
**Review Date:** 2026-11-29

---

## 1. Summary of the Proposed Implementation

`smart-waste-upgrade.zip` contains **14 text files (~68 KB total)** implementing a full Phase 3–6 upgrade on top of the existing project:

- **App & Inference Upgrade (`Deployment/app.py`, `Deployment/inference.py`):** Replaces the Baseline CNN inference in Streamlit with MobileNetV2 (`find_model()` prioritizing `mobilenetv2_combined.keras` → `mobilenetv2_trashnet_v2.keras` → `mobilenetv2_best.keras`), adds **Camera** input alongside Upload and Web link, applies `ImageOps.exif_transpose()` for phone photos, enforces a 10 MB size cap and public-IP SSRF checks on URLs, and introduces a 3-page sidebar navigation (`Classify`, `History`, `Dashboard`).
- **Disposal Guidance (`Deployment/disposal.py`):** Provides structured disposal instructions aligned with India's Solid Waste Management (SWM) Rules, 2026 four streams (`wet`, `dry`, `sanitary`, `special care`) for all six model labels plus fallback steps (`UNCERTAIN_STEPS`) when confidence falls below the warning threshold.
- **SQLite History & CSV Export (`Deployment/history.py`):** Adds `history/predictions.db` (`predictions` table), category filtering, confidence summary metrics, formula-injection-escaped CSV download, and guarded delete-all support.
- **Data Splitting & Training Fix (`src/common.py`, `src/train_mobilenet.py`):** Fixes a **critical split bug** confirmed in the existing `src/train_mobilenet.py` (`shuffle=True` for train + `shuffle=False` for val in `image_dataset_from_directory` caused `val_ds` to contain **only `plastic` (309) and `trash` (128)** with **340 overlapping images** in `train_ds`). Replaces it with deterministic `sklearn.model_selection.train_test_split(..., stratify=...)`, adds CLI `--data {trashnet, combined}`, saves new checkpoints (`mobilenetv2_trashnet_v2.keras` / `mobilenetv2_combined.keras`) without overwriting `models/mobilenetv2_best.keras`, and logs validation threshold tables.
- **RealWaste Preparation (`src/prepare_realwaste.py`):** Maps 6 of 9 RealWaste folders into `Data/RealWaste/{train,val,test}/<class>` (70/15/15 split), deduplicating exact byte MD5 matches against TrashNet and within RealWaste.
- **Unified Evaluation & Tests (`src/evaluate_models.py`, `tests/test_core.py`, `requirements-dev.txt`):** Evaluates Baseline CNN and all available MobileNetV2 models across TrashNet and RealWaste test sets into `results/evaluation/`, feeding the Dashboard page, and adds 13 unit/smoke/AppTest test cases.

---

## 2. Existing Versus Proposed File Comparison

### Overlapping Files (5 Files Replaced if Extracted Directly)

| File | Existing Version | Proposed ZIP Version | Impact of Replacement |
|---|---|---|---|
| `.gitignore` | 51 lines; ignores `__pycache__`, `.venv`, `scratch/`, etc. | 55 lines; keeps lines 1–50 identical, adds `Data/RealWaste/`, `realwaste*.zip`, `history/` | Safe, additive |
| `Deployment/app.py` | 146 lines; single-page Baseline CNN (`weights/modelnew.h5`) via `utils.py`, threshold slider default `0.60`, upload + URL | 249 lines; 3-page app (`Classify`, `History`, `Dashboard`), MobileNetV2 via `inference.py`, Camera + Upload + URL, disposal advice, SQLite history, threshold slider default `0.70` | **Replaces Baseline CNN in UI**; leaves `Deployment/utils.py` unused by `app.py` |
| `Deployment/requirements.txt` | 6 lines unpinned: `streamlit`, `tensorflow`, `keras`, `numpy`, `pillow`, `urllib3` | 6 lines: `tensorflow==2.21.0`, `keras==3.15.1`, `streamlit==1.65.0`, `numpy`, `pandas`, `pillow` | Adds `pandas` (needed for History/Dashboard), removes unused `urllib3`; pins match `.venv` |
| `README.md` | 309 lines: 2023 original README + Phase 1–2 local run & benchmark sections | 94 lines: concise project README referencing `docs/ORIGINAL_README.md` | **Overwrites current README**; moves old text to `docs/ORIGINAL_README.md` |
| `src/train_mobilenet.py` | 248 lines: hardcoded `Data/Train`, buggy `image_dataset_from_directory` split, writes `models/mobilenetv2_best.keras` | 168 lines: CLI `--data {trashnet, combined}`, `sklearn` stratified split (`common.py`), saves `mobilenetv2_trashnet_v2.keras` / `mobilenetv2_combined.keras` | Replaces buggy training script while preserving `models/mobilenetv2_best.keras` |

### New Files Added by ZIP (9 Files)
- `Deployment/disposal.py`, `Deployment/history.py`, `Deployment/inference.py`
- `docs/ORIGINAL_README.md` *(note: actually a copy of the current 2026-10-12 `README.md` with `images/` rewritten to `../images/`, NOT the untouched 2023 `raison024` README)*
- `requirements-dev.txt` (`-r Deployment/requirements.txt`, `scikit-learn`, `matplotlib`, `pytest`)
- `src/common.py`, `src/prepare_realwaste.py`, `src/evaluate_models.py`
- `tests/test_core.py`

### Existing Files Preserved Untouched by ZIP
- **Models & Checkpoints:** `weights/modelnew.h5` (32.60 MB), `models/mobilenetv2_best.keras` (22.62 MB)
- **Existing Results:** `results/baseline/*`, `results/model_comparison/*`, `results/verification/*`, `results/training_history_mobilenetv2.json`
- **Datasets & Labels:** `Data/Train/*` (2,186 `.jpg`), `Data/Test/*` (343 `.jpg`), `Labels.txt`, `visualize/*`, `images/*`
- **Existing Scripts & Docs:** `Deployment/utils.py`, `evaluate_baseline.py`, `test_baseline_smoke.py`, `src/evaluate_comparison.py`, `src/audit_verification.py`, `smart_garbage.ipynb`, `PROJECT_RECOVERY_REPORT.md`

---

## 3. Conflicting Files

1. **`Deployment/app.py` vs `Deployment/utils.py` + `test_baseline_smoke.py` + `src/evaluate_models.py`:**
   - The new `Deployment/app.py` stops importing `Deployment/utils.py`, yet **`src/evaluate_models.py` (L39) and `test_baseline_smoke.py` (L16) still depend on `Deployment/utils.py`** (`load_baseline_model`, `preprocess`, `gen_labels`).
   - Also, `Deployment/utils.py` becomes dead weight for the app itself unless Baseline CNN is kept as an optional fallback/comparison selector in the sidebar.
2. **`README.md` vs `docs/ORIGINAL_README.md`:**
   - The ZIP replaces `README.md` completely and stores the current `README.md` at `docs/ORIGINAL_README.md` (with `../images/` paths). That means `docs/ORIGINAL_README.md` still contains the Phase 1–2 commands referencing the **old** `src/train_mobilenet.py` (`models/mobilenetv2_best.keras`) and `.\.venv\Scripts\Activate.ps1` (which fails in repo root because `.venv` is in `..\.venv`).
3. **`src/train_mobilenet.py` vs `src/evaluate_comparison.py` / `src/audit_verification.py`:**
   - Replacing `src/train_mobilenet.py` changes its CLI (now requires `--data {trashnet, combined}` and no longer produces `models/mobilenetv2_best.keras` or `results/training_history_mobilenetv2.json`), whereas `src/evaluate_comparison.py` and `src/audit_verification.py` still target `models/mobilenetv2_best.keras`. (Existing checkpoints/results remain preserved, but those scripts reflect the pre-upgrade phase.)
4. **`Deployment/requirements.txt` / `requirements-dev.txt` vs current `.venv`:**
   - Currently `C:\smart-waste-segregation\.venv` has `tensorflow==2.21.0`, `keras==3.15.1`, `streamlit==1.65.0`, `pandas==3.0.6`, `scikit-learn==1.9.1`, `matplotlib==3.11.2`, **but `pytest` is NOT installed in `.venv`**. Running `python -m pytest tests test_baseline_smoke.py` fails until `pytest` is installed.
5. **`.gitignore` vs `models/` and `results/`:**
   - `.gitignore` adds `Data/RealWaste/`, `realwaste*.zip`, and `history/`, but does **not** ignore `models/*.keras` (`mobilenetv2_trashnet_v2.keras`, `mobilenetv2_combined.keras` ~23 MB each) or `results/evaluation/` (`predictions_*.csv`). Committing future trained checkpoints directly to Git will grow repository size significantly.

---

## 4. Confirmed Bugs

1. **Fixed `0.70` Confidence Threshold — Validation Threshold Never Reaches the App (`Deployment/app.py` L99 vs `src/train_mobilenet.py` L133–157):**
   - `src/train_mobilenet.py` computes `validation.thresholds` and writes a comment: `# Threshold table on validation data: use this to choose the app's warning threshold.`
   - However, **`Deployment/app.py` L99 hardcodes `0.70`** (`st.sidebar.slider("Confidence warning threshold", 0.10, 0.95, 0.70, 0.05)`) and **never reads `results/training_history_*.json` or `results/evaluation/metrics.json`**. There is also no `"recommended_threshold"` field saved by `train_mobilenet.py`.
2. **Web Link Re-downloads Image on Every Streamlit Rerun (`Deployment/app.py` L53–58):**
   - `get_input_image()` calls `fetch_image_bytes(url)` uncached directly inside `if url.strip():`. Moving the confidence threshold slider or clicking `Classify` triggers a rerun that **downloads the remote URL again from scratch** on every interaction.
3. **Uncaught HTTP Exceptions in URL Fetcher (`Deployment/inference.py` L79–83):**
   - `fetch_image_bytes()` only catches `except OSError as exc:`. Verified in Python 3.12: `issubclass(http.client.HTTPException, OSError)` is **`False`**. Malformed HTTP responses (`RemoteDisconnected`, `IncompleteRead`, `BadStatusLine`) or `ValueError` inside `urlopen` will escape and crash `app.py` instead of showing a friendly error.
4. **Fragile Import-Order Side Effect in `src/` (`src/train_mobilenet.py` L24–26, `src/evaluate_models.py` L25–27 & L39):**
   - `from inference import ...` and `from utils import ...` inside `src/` only work because `from common import ...` runs `sys.path.insert(0, str(REPO_ROOT / "Deployment"))` at module import time. Reordering imports or running `python -m src.evaluate_models` breaks with `ModuleNotFoundError`.
5. **EXIF Orientation Mismatch Between Training/Evaluation and App Inference (`src/train_mobilenet.py` L37 vs `src/evaluate_models.py` L53 vs `Deployment/inference.py` L50):**
   - `Deployment/inference.py` (`open_image`) applies `ImageOps.exif_transpose(image)`, rotating phone-camera photos upright.
   - `src/train_mobilenet.py` (`tf.io.decode_image`) and `src/evaluate_models.py` (`Image.open`) **do NOT apply `exif_transpose`**. If RealWaste or real-world JPEGs contain EXIF orientation tags, training/evaluation and live app inference see different orientations.
6. **Tests Pollute the Working Directory with a Real SQLite DB (`tests/test_core.py` L140–147):**
   - `test_app_pages_open("History")` runs `Deployment/app.py` without patching `history.DEFAULT_DB`, creating `history/predictions.db` inside the repository during `pytest`.
7. **Inconsistent Units in History Table (`Deployment/app.py` L151–154):**
   - `confidence` is multiplied by `100` and renamed `confidence (%)` (e.g., `78.4`), while `threshold` stays a decimal fraction (`0.7`) in the adjacent column.
8. **Silent Dependency on `Deployment/utils.py` (`src/evaluate_models.py` L39):**
   - `src/evaluate_models.py` imports `from utils import load_baseline_model, preprocess`, which is NOT included in the ZIP and would break if `utils.py` were removed during cleanup.
9. **Missing Image Validation in `src/prepare_realwaste.py` (L84–107):**
   - Files are copied using only suffix + `md5` checks without `PIL.Image.verify()`. Any truncated or corrupt image in an extracted RealWaste download will be copied into `Data/RealWaste/` and crash `tf.io.decode_image()` mid-training.
10. **Cross-Class Exact Duplicates Inside `Data/Train` Not Handled by `build_splits()` (`src/common.py` L54–68):**
    - Verified on disk: `Data/Train` has **2,186 files but only 2,183 unique MD5 hashes** — 3 exact duplicate image pairs exist across different classes (`glass/glass115.jpg == metal/metal91.jpg`, `glass/glass176.jpg == plastic/plastic152.jpg`, `glass/glass389.jpg == plastic/plastic332.jpg`). `build_splits()` only checks path overlap (`{p for p, _ in train} & {p for p, _ in val}`), so identical images with conflicting labels can sit across train and val.
11. **Incomplete CSV Formula Sanitization (`Deployment/history.py` L64–68):**
    - Escapes `=`, `+`, `-`, `@`, but misses leading `\t` and `\r` characters used in spreadsheet CSV injection payloads.

---

## 5. Potential Risks

1. **Blind Model Auto-Selection (`Deployment/inference.py` L17–30):**
   - `find_model()` unconditionally selects `mobilenetv2_combined.keras` merely because the file exists, even before running `src/evaluate_models.py` or verifying whether RealWaste training degraded accuracy on indoor/TrashNet items. There is also **no UI selector** to switch between `mobilenetv2_combined`, `mobilenetv2_trashnet_v2`, `mobilenetv2_best`, and `Baseline CNN`.
2. **Near-Duplicate Data Leakage in RealWaste (`src/prepare_realwaste.py` L74–94):**
   - Only exact byte `md5` hashes are deduplicated. Landfill datasets like RealWaste frequently contain consecutive burst shots, slightly shifted angles, or re-compressed variants of the same object. Random 70/15/15 shuffling per class can split near-duplicates across `train`, `val`, and `test`, inflating RealWaste metrics.
3. **Mapping `"Miscellaneous Trash"` → `"trash"` & Dropping 3 RealWaste Classes (`src/prepare_realwaste.py` L24–31):**
   - Drops `Food Organics`, `Textile Trash`, and `Vegetation`, mapping only `Miscellaneous Trash` to `trash`. Because RealWaste items are landfill waste while TrashNet items are mostly clean studio waste, domain distribution shifts and `trash` false positives (already high in `mobilenetv2_best.keras` at 20.69% precision) require post-training evaluation before assuming improvement.
4. **Mixed-Domain Validation Selection in `--data combined` (`src/common.py` L61–63):**
   - Combines an 80/20 TrashNet split with a 70/15/15 RealWaste split, meaning `val` has unequal domain proportions and `ModelCheckpoint` optimizes combined `val_loss` without reporting per-domain validation scores.
5. **Disposal Advice Accuracy & Edge Cases (`Deployment/disposal.py`):**
   - *Verified accurate:* Reference to India's **SWM Rules, 2026** four streams (`wet`, `dry`, `sanitary`, `special care`, effective April 1, 2026) is accurate.
   - *Remaining risks:* The classifier still only outputs 6 dry/trash classes (no `wet`, `sanitary`, or `special care` output), so food waste, e-waste, soiled diapers, ceramics/Pyrex, thermal paper receipts, and multi-layer plastic films uploaded by users will be forced into one of the 6 labels. Also, `trash` predictions have historically low precision (20.7%), making the "verify recyclable parts" guidance critical.
6. **Model State Cache Key (`Deployment/app.py` L116–124):**
   - Caching predictions solely by `image_id` (not including `model_name`) would display stale predictions if a model selector is added later.
7. **Small-Class Rounding Edge Case (`src/prepare_realwaste.py` L95–96):**
   - `round(len(unique) * 0.15)` can produce `0` validation/test files on very small custom datasets (< 4 images), causing `list_samples()` to raise `ValueError: No images found`.

---

## 6. Recommended Corrections (Before / During Integration)

1. **Make Threshold Selection Data-Driven (`src/train_mobilenet.py` + `Deployment/app.py`):**
   - Save a `"recommended_threshold"` (e.g., lowest threshold on validation data achieving target accepted accuracy such as `>= 85%`) in `results/training_history_<model>.json` or `results/evaluation/metrics.json`.
   - Have `Deployment/app.py` load the recommended threshold for the active model (falling back to `0.70` only if no evaluation/history JSON exists) and display the expected validation coverage/accuracy in the sidebar.
2. **Add Explicit Model Selection & Evaluation Guardrails (`Deployment/inference.py` + `Deployment/app.py`):**
   - Add a sidebar **Model** dropdown listing available evaluated checkpoints (including `Baseline CNN` as a comparison option) with a clear label showing whether the model has evaluation results in `results/evaluation/metrics.json`.
   - Cache `st.session_state["result"]` by `(model_key, image_id)`.
3. **Add Near-Duplicate Auditing & Image Integrity Checks (`src/prepare_realwaste.py` + `src/common.py`):**
   - Run `Image.open(p).verify()` before copying RealWaste images into `Data/RealWaste/`.
   - Add perceptual hashing (e.g., 8x8 grayscale dHash / aHash using Pillow + NumPy, no extra dependencies required) to flag near-duplicate clusters during RealWaste preparation and keep cluster members in the same split (or warn/deduplicate).
   - Deduplicate or group the 3 cross-class MD5 pairs in `Data/Train` during `build_splits()` so identical files aren't split across train and val.
4. **Fix Confirmed App & Pipeline Bugs:**
   - Cache or store fetched `Web link` bytes in `st.session_state` keyed by URL so slider changes don't re-fetch over HTTP.
   - Catch `(OSError, http.client.HTTPException, ValueError)` in `Deployment/inference.py:fetch_image_bytes()`.
   - Apply `ImageOps.exif_transpose()` consistently in `src/evaluate_models.py` (and handle EXIF orientation during training dataset loading if RealWaste uses EXIF tags).
   - Add explicit `sys.path` setup in `src/train_mobilenet.py` and `src/evaluate_models.py` instead of relying on `common.py` import side effects; decide whether to keep `Deployment/utils.py` explicitly for Baseline CNN or fold `load_baseline_model` / `preprocess_baseline` into `Deployment/inference.py`.
   - Display `threshold` as `%` alongside `confidence (%)` on the History page, sanitize `\t`/`\r` in `to_csv()`, and isolate `history.DEFAULT_DB` via `monkeypatch` in `tests/test_core.py`.
   - Strengthen `Deployment/disposal.py` cautions for ceramics/mirrors/Pyrex (`glass`), thermal receipts/laminated paper (`paper`), multi-layer wrappers (`plastic`), and wet food-soiled items across all recyclable classes.
5. **Preserve Documentation Accuracy:**
   - Keep `PROJECT_RECOVERY_REPORT.md` intact, preserve `docs/ORIGINAL_README.md` cleanly without broken `.venv` instructions, and document the actual parent `.venv` path (`..\.venv\Scripts\Activate.ps1`).

---

## 7. Safe Integration Plan

1. **Create a Backup / Feature Branch First (Do Not Touch `main` Directly):**
   - Create and switch to `git checkout -b feature/claude-upgrade` from clean `main` (`3c13c72`).
   - All existing checkpoints (`weights/modelnew.h5`, `models/mobilenetv2_best.keras`) and existing results (`results/baseline/`, `results/model_comparison/`, `results/verification/`) remain safely preserved on `main` and untouched on disk.
2. **Install Dev Test Dependency in `.venv`:**
   - Install `pytest` into `C:\smart-waste-segregation\.venv` (`pip install -r requirements-dev.txt`, verifying no unwanted downgrade/upgrade of `tensorflow==2.21.0`, `keras==3.15.1`, `streamlit==1.65.0`).
3. **Staged Code Integration (Selectively Merge Rather Than Blind Overwrite):**
   - Add new standalone modules first: `Deployment/disposal.py`, `Deployment/history.py`, `Deployment/inference.py`, `src/common.py`, `src/prepare_realwaste.py`, `src/evaluate_models.py`, `tests/test_core.py`, `requirements-dev.txt`, updated `.gitignore`.
   - Apply the recommended bug fixes above (`HTTPException` catch, cached URL fetch, validation-derived threshold, sidebar model selector, EXIF consistency, `tmp_path` DB fixture in `test_core.py`, explicit `sys.path`).
   - Merge `Deployment/app.py`, `Deployment/requirements.txt`, `src/train_mobilenet.py`, and `README.md` while keeping `Deployment/utils.py` intact (or explicitly imported) so `test_baseline_smoke.py` and baseline evaluation never break.
4. **Train New Fixed-Split Model(s) Without Overwriting `mobilenetv2_best.keras`:**
   - Train `python src/train_mobilenet.py --data trashnet` → `models/mobilenetv2_trashnet_v2.keras`.
   - Optionally download RealWaste, run `prepare_realwaste.py` (with integrity + near-duplicate checks), and train `--data combined` → `models/mobilenetv2_combined.keras`.
   - Run `python src/evaluate_models.py` to generate `results/evaluation/metrics.json` comparing Baseline CNN, `mobilenetv2_best`, `mobilenetv2_trashnet_v2`, and `mobilenetv2_combined` on `Data/Test` (and `Data/RealWaste/test`).

---

## 8. Recommended Testing Sequence

Run in order from `C:\smart-waste-segregation\Smart-Garbage-Segregation` using `..\.venv\Scripts\python.exe`:

1. **Baseline Regression Check (Pre- and Post-Merge):**
   ```powershell
   ..\.venv\Scripts\python.exe test_baseline_smoke.py
   ```
   Confirms `Deployment/utils.py`, `Labels.txt`, `weights/modelnew.h5`, and baseline inference remain unbroken (6/6 pass).
2. **Unit & App Smoke Suite (New Tests + Fixed DB Isolation):**
   ```powershell
   ..\.venv\Scripts\python.exe -m pytest tests test_baseline_smoke.py -v
   ```
   Verifies `disposal.py`, `inference.py` (preprocessing `[0, 255]`, EXIF rotation, SSRF/URL validation), `history.py` (SQLite CRUD & CSV formula escaping), `common.py` (disjoint stratified split), `prepare_realwaste.py` (filtering + deduplication), `mobilenetv2_best.keras` inference, and all 3 Streamlit `AppTest` pages (`Classify`, `History`, `Dashboard`).
3. **End-to-End Streamlit Interactive Test (`AppTest` + Manual Browser Check):**
   - Test `Upload` with `visualize/plastic25.jpg`, `visualize/trash91.jpg`, and a non-TrashNet real-world phone photo.
   - Verify `Classify` → SQLite row persisted → slider threshold dynamically switches between guidance and low-confidence warning without re-fetching URL or duplicating DB rows → `History` filter & CSV export → `Dashboard` charts & confusion matrix.
4. **Fixed-Split Training & Evaluation Verification (After User Approval):**
   ```powershell
   ..\.venv\Scripts\python.exe src\train_mobilenet.py --data trashnet
   ..\.venv\Scripts\python.exe src\evaluate_models.py
   ```
   Verify `Data/Test` remains strictly unseen during training, check validation threshold coverage/accuracy, and inspect `results/evaluation/summary.csv` before defaulting any newly trained model in the app.
