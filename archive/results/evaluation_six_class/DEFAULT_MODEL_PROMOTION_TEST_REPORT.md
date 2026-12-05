# Default Model Promotion & Full Application Test Report

**Branch:** `feature/realwaste-integration`  
**Repository:** [Smart-Garbage-Segregation](file:///C:/smart-waste-segregation/Smart-Garbage-Segregation)  
**Date:** `2026-11-30`  
**Status:** Promoted `models/mobilenetv2_combined.keras` as default (`0.50` validation-selected threshold); all automated and live UI tests passed (**no Git commit or push performed**).

---

## 1. Files Modified & Exact Configuration Changes

No model weights or historical evaluation artifacts were modified, retrained, deleted, or renamed. Only three existing files were updated (plus this report):

1. **[Deployment/inference.py](file:///C:/smart-waste-segregation/Smart-Garbage-Segregation/Deployment/inference.py#L20-L35)**
   - Reordered `MODEL_CANDIDATES` to promote `models/mobilenetv2_combined.keras` to index `0`:
     ```python
     MODEL_CANDIDATES = [
         ("mobilenetv2_combined", "mobilenetv2_combined.keras", "MobileNetV2 (TrashNet + RealWaste)", "mobilenet"),
         ("mobilenetv2_trashnet_v2", "mobilenetv2_trashnet_v2.keras", "MobileNetV2 (TrashNet, fixed split)", "mobilenet"),
         ("mobilenetv2_best", "mobilenetv2_best.keras", "MobileNetV2 (original)", "mobilenet"),
     ]
     ```
   - `discover_models(models_dir, weights_dir=WEIGHTS_DIR)` still appends `("baseline_cnn", "modelnew.h5", "Baseline Custom CNN (original)", "baseline")` from `weights/`, preserving all four models in the sidebar selector.
   - `Deployment/app.py` required **no changes**: line 135 (`st.sidebar.selectbox(..., index=0)`) already defaults to `available[0]`, and line 142 (`load_validation_threshold(model_key, RESULTS_DIR)`) already loads `validation.selected_threshold.threshold` (`0.50`) directly from [training_history_mobilenetv2_combined.json](file:///C:/smart-waste-segregation/Smart-Garbage-Segregation/results/training_history_mobilenetv2_combined.json) without reading any test-set metrics.

2. **[tests/test_core.py](file:///C:/smart-waste-segregation/Smart-Garbage-Segregation/tests/test_core.py)**
   - Updated [test_model_discovery_promotes_combined_default_and_preserves_all_models](file:///C:/smart-waste-segregation/Smart-Garbage-Segregation/tests/test_core.py#L104-L129) to verify `mobilenetv2_combined.keras` is default (`find_model`), all four models appear in priority order (`mobilenetv2_combined`, `mobilenetv2_trashnet_v2`, `mobilenetv2_best`, `baseline_cnn`), and fallback order (`trashnet_v2` → `best`) holds if newer checkpoints are absent.
   - Updated [test_validation_threshold_loading](file:///C:/smart-waste-segregation/Smart-Garbage-Segregation/tests/test_core.py#L132-L152) to verify real repo thresholds: `mobilenetv2_combined` = `0.50`, `mobilenetv2_trashnet_v2` = `0.50`, `mobilenetv2_best` = `None`, `baseline_cnn` = `None`.
   - Added [test_all_four_models_discover_load_and_predict_both_test_sets](file:///C:/smart-waste-segregation/Smart-Garbage-Segregation/tests/test_core.py#L411-L441) verifying loading, shape `(6,)`, probability sum `1.0`, non-negativity, and disposal guidance lookup for **all four models** on representative images from both `Data/Test` (`cardboard353.jpg`) and `Data/RealWaste/test` (`Miscellaneous Trash_10.jpg`).
   - Updated [test_threshold_ui_labels_fallback_and_validation_selected](file:///C:/smart-waste-segregation/Smart-Garbage-Segregation/tests/test_core.py#L444-L499) for the promoted `0.50` default and `0.60` fallback when switching to `MobileNetV2 (original)`.
   - Added [test_app_end_to_end_classify_switch_history_and_dashboard](file:///C:/smart-waste-segregation/Smart-Garbage-Segregation/tests/test_core.py#L502-L561) verifying full classification, disposal guidance, SQLite history storage (isolated `tmp_path` DB), threshold warning trigger (`0.90`), model switching without stale predictions or thresholds, CSV export, and Dashboard rendering across both test sets and all four models.

3. **[README.md](file:///C:/smart-waste-segregation/Smart-Garbage-Segregation/README.md#L61-L65)**
   - Updated the documented model priority order (`mobilenetv2_combined.keras` → `mobilenetv2_trashnet_v2.keras` → `mobilenetv2_best.keras` → `Baseline Custom CNN`) and default `0.50` validation threshold note.

---

## 2. Default Model & All-4-Model Selection Verification

| Selector Index | Model Key | Display Name | Checkpoint File | Threshold Source & Value | Default |
|---:|---|---|---|---|---|
| **0** | `mobilenetv2_combined` | `MobileNetV2 (TrashNet + RealWaste)` | [models/mobilenetv2_combined.keras](file:///C:/smart-waste-segregation/Smart-Garbage-Segregation/models/mobilenetv2_combined.keras) | **Validation-selected (`0.50`)** via [training_history_mobilenetv2_combined.json](file:///C:/smart-waste-segregation/Smart-Garbage-Segregation/results/training_history_mobilenetv2_combined.json) *(val accepted acc: 85.8%, coverage: 93.2%)* | **Yes** |
| **1** | `mobilenetv2_trashnet_v2` | `MobileNetV2 (TrashNet, fixed split)` | [models/mobilenetv2_trashnet_v2.keras](file:///C:/smart-waste-segregation/Smart-Garbage-Segregation/models/mobilenetv2_trashnet_v2.keras) | Validation-selected (`0.50`) via [training_history_mobilenetv2_trashnet_v2.json](file:///C:/smart-waste-segregation/Smart-Garbage-Segregation/results/training_history_mobilenetv2_trashnet_v2.json) *(val accepted acc: 87.2%, coverage: 96.3%)* | Manual |
| **2** | `mobilenetv2_best` | `MobileNetV2 (original)` | [models/mobilenetv2_best.keras](file:///C:/smart-waste-segregation/Smart-Garbage-Segregation/models/mobilenetv2_best.keras) | Uncalibrated fallback (`0.60`, `FALLBACK_THRESHOLD`) | Manual |
| **3** | `baseline_cnn` | `Baseline Custom CNN (original)` | [weights/modelnew.h5](file:///C:/smart-waste-segregation/Smart-Garbage-Segregation/weights/modelnew.h5) | Uncalibrated fallback (`0.60`, `FALLBACK_THRESHOLD`) | Manual |

- **No test-set tuning:** `load_validation_threshold()` only reads `results/training_history_<model_key>.json` (`validation.selected_threshold`) and never inspects `results/evaluation/metrics.json` or test data.
- **No stale predictions on model switch:** [Deployment/app.py](file:///C:/smart-waste-segregation/Smart-Garbage-Segregation/Deployment/app.py#L217-L219) gates `show_result(...)` on `result.get("model_key") == model_key and result.get("image_id") == image_id`, and each sidebar slider uses `key=f"threshold_{model_key}"`. Both automated `AppTest` and live browser checks confirmed that switching models immediately clears the previous model's result banner/guidance and swaps to the target model's threshold.

---

## 3. Test Commands & Pass/Fail Results

All tests used isolated temporary SQLite databases (`tmp_path` / `<Artifact Directory>/scratch/live_ui_predictions.db`). Repository `history/predictions.db` remained absent (`False`).

| Test Suite / Check | Exact Command | Result | Duration / Notes |
|---|---|---|---|
| **Targeted Promotion & E2E Tests (`pytest`)** | `C:\Program Files\Python312\python.exe -m pytest tests\test_core.py -k "model_discovery or validation_threshold or all_four_models or threshold_ui or end_to_end or history_add" -v` | **PASS (6 / 6)** | `6 passed, 20 deselected, 1 warning in 54.78s` |
| **`.venv` Baseline Smoke Tests** | `C:\smart-waste-segregation\.venv\Scripts\python.exe test_baseline_smoke.py` | **PASS (6 / 6)** | `test_gen_labels`, `test_model_loading_and_architecture`, RGB/RGBA/Gray preprocessing, distribution, `visualize/plastic25.jpg` inference |
| **Full `pytest` Suite (`tests/` + `test_baseline_smoke.py`)** | `C:\Program Files\Python312\python.exe -m pytest tests test_baseline_smoke.py -v` | **PASS (32 / 32)** | `32 passed, 4 warnings in 224.18s (0:03:44)`, `0` failed, `0` skipped |
| **Live Streamlit Startup & Browser UI Verification** | `C:\smart-waste-segregation\.venv\Scripts\python.exe -m streamlit run Deployment\app.py --server.headless true --server.port 8509 --browser.gatherUsageStats false` *(with `WASTE_HISTORY_DB` isolated outside repo)* | **PASS** | Uvicorn bound cleanly on `http://localhost:8509`; manual browser session verified `Classify`, uploads, model switching, `History` + CSV download, and `Dashboard` cleanly |

### Live Browser UI Findings (`http://localhost:8509`, `BROWSER_HOST_FACTS` verified)
- **Initial Load (`Classify`):** Default dropdown value `MobileNetV2 (TrashNet + RealWaste)`, threshold slider `0.50`, captions `Checkpoint: mobilenetv2_combined.keras` and `Threshold source: Validation-selected (50%) — val accepted accuracy: 85.8%, coverage: 93.2%`. All four models visible and selectable in dropdown.
- **Image Uploads with Default Model (`mobilenetv2_combined.keras`):**
  - Uploaded `realwaste_trash_10.jpg` (`Data/RealWaste/test/trash/Miscellaneous Trash_10.jpg`) → predicted **`Trash` (`62.7%` confidence)**, disposal stream `Check manually: mixed / non-recyclable (or uncertain) waste`.
  - Uploaded `trashnet_cardboard353.jpg` (`Data/Test/cardboard/cardboard353.jpg`) → predicted **`Paper` (`74.8%` confidence)**, disposal stream `Dry waste (recyclable)`.
- **Model Switching (Stale Prediction & Threshold Isolation):** With `realwaste_trash_10.jpg` still loaded, switching to `MobileNetV2 (original)` (`0.60`), `Baseline Custom CNN (original)` (`0.60`), and `MobileNetV2 (TrashNet, fixed split)` (`0.50`) immediately cleared the prior classification banner/guidance and displayed the correct per-model checkpoint caption and threshold.
- **SQLite `History` & CSV Export:** Both predictions persisted cleanly in the isolated SQLite DB (`confidence` `0.6269` & `0.7484`, `threshold` `0.5`, `low_confidence` `0`, `model_name` `"MobileNetV2 (TrashNet + RealWaste)"`), bar chart rendered, and clicking `Download CSV` produced valid [prediction_history.csv](file:///C:/Users/chapp/.gemini/antigravity/brain/ac69d95c-2a1d-4f6b-80a3-63530a0d410d/browser_sandbox/downloads/prediction_history.csv).
- **`Dashboard` Rendering:** Both `TrashNet test` (`343` images) and `RealWaste test` (`537` images) rendered cleanly across all 4 models, class charts (`F1`, `Recall`, `Precision`), confusion matrix, and confidence-threshold table (verified in screenshot [final_step_30.png](file:///C:/Users/chapp/.gemini/antigravity/brain/ac69d95c-2a1d-4f6b-80a3-63530a0d410d/browser_evidence/62fafa5d-f14f-4d40-a291-33528d2e54db/final_step_30.png)).
- **Cleanup:** Streamlit background server was shut down cleanly after verification.

---

## 4. Checkpoint & Test Dataset Integrity Verification

| Asset | Post-Test Verification |
|---|---|
| [models/mobilenetv2_combined.keras](file:///C:/smart-waste-segregation/Smart-Garbage-Segregation/models/mobilenetv2_combined.keras) | `23,716,514` bytes • SHA-256 `4db3b5b80c55d53db607f19d0bd37cf941e1d345d70fcbda93c5b268d7fe4667` (unchanged) |
| [models/mobilenetv2_trashnet_v2.keras](file:///C:/smart-waste-segregation/Smart-Garbage-Segregation/models/mobilenetv2_trashnet_v2.keras) | `23,716,514` bytes • SHA-256 `180c433b1a24c0b68a675931b088381888ad7b5449edba3b559b11ef6f8cd4ba` (unchanged) |
| [models/mobilenetv2_best.keras](file:///C:/smart-waste-segregation/Smart-Garbage-Segregation/models/mobilenetv2_best.keras) | `23,716,514` bytes • SHA-256 `46d4a056d90c31b038424b3d414f66328f96d760dec7ee8b064012e407e63a3f` (unchanged) |
| [weights/modelnew.h5](file:///C:/smart-waste-segregation/Smart-Garbage-Segregation/weights/modelnew.h5) | `34,186,712` bytes • SHA-256 `2b15bc27c370c2a6c38a8c69b60a22eea4d8a86b3b2df28f797db9a3e64ffcae` (unchanged) |
| `Data/Test` | `343` files (untouched) |
| `Data/RealWaste/test` | `537` files (untouched) |
| Historical results (`results/baseline/`, `results/model_comparison/`, `results/verification/`) | Completely untouched |

---

## 5. Warnings & Remaining Notes

- **Pytest Warnings (`4` warnings in `32` tests — Non-Blocking):**  
  `test_all_four_models_discover_load_and_predict_both_test_sets` plus the 3 model-loading tests in `test_baseline_smoke.py` emit Keras `UserWarning: Do not pass an input_shape/input_dim argument to a layer` from legacy `Conv2D(..., input_shape=(300, 300, 3))` in [Deployment/utils.py](file:///C:/smart-waste-segregation/Smart-Garbage-Segregation/Deployment/utils.py#L64). It builds the exact layout needed by legacy `weights/modelnew.h5` and does not affect MobileNetV2 or prediction correctness.
- **TensorFlow Runtime Notices (Benign):**  
  Standard native-Windows CPU-only notice (`TensorFlow GPU support is not available on native Windows`) and oneDNN floating-point notice appear on stderr during TensorFlow import.
- **Remaining Project Notes:**
  - `pytest` is installed in the system Python (`C:\Program Files\Python312\python.exe`), while `C:\smart-waste-segregation\.venv` runs the Streamlit app cleanly (both share TF `2.21.0`).
  - Domain & license caveats from [DEPLOYMENT_READINESS_REVIEW.md](file:///C:/smart-waste-segregation/Smart-Garbage-Segregation/results/evaluation/DEPLOYMENT_READINESS_REVIEW.md) still apply (`mobilenetv2_combined.keras` underperforms on studio TrashNet `trash`/`plastic` compared to `mobilenetv2_trashnet_v2.keras`; RealWaste is **CC BY-NC-SA 4.0** non-commercial; closed-set 6-class taxonomy excludes wet/sanitary/special-care waste).
  - Changes remain uncommitted on `feature/realwaste-integration` per instructions.
