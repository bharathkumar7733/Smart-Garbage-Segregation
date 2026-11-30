# Smart Waste Segregation Assistant

Classifies waste images into **cardboard, glass, metal, paper, plastic, or trash**,
provides confidence-aware disposal guidance aligned with India's Solid Waste Management
Rules, 2026, logs prediction history to SQLite with CSV export, and presents a model
comparison dashboard.

## Credits & Attribution

This project extends the original [Smart Garbage Segregation](https://github.com/raison024/Smart-Garbage-Segregation)
repository by **Raison Sabu** and **Melbin Martin**, who created the original TrashNet-based
folder layout, the baseline custom Sequential CNN (`weights/modelnew.h5`), the Intel oneAPI/oneDNN
baseline notebook (`smart_garbage.ipynb`), and the initial Streamlit app (`Deployment/utils.py`).
Their original 2023 project README is preserved in [docs/ORIGINAL_README.md](docs/ORIGINAL_README.md).

Added in the upgraded assistant:

- Deterministic stratified MobileNetV2 training pipeline (`src/train_mobilenet.py`)
- Cross-class duplicate filtering in `Data/Train` and exact + perceptual-hash deduplication
  and cluster-grouped splitting for optional RealWaste preparation (`src/prepare_realwaste.py`)
- Unified evaluation of all checkpoints on separate test sets (`src/evaluate_models.py`)
- Validation-selected confidence threshold support (`training_history_<model>.json`)
- Explicit sidebar model selector, Upload / Camera / Web-link input, disposal advice,
  SQLite history with CSV export, and model comparison dashboard (`Deployment/app.py`)
- Automated unit, split-integrity, and Streamlit `AppTest` checks (`tests/test_core.py`)

## Setup

Tested on Python 3.12. Run commands from the repository root (`Smart-Garbage-Segregation/`).
Note that if your virtual environment lives one level up at `..\.venv`, activate it with:

```powershell
..\.venv\Scripts\Activate.ps1
pip install -r requirements-dev.txt
streamlit run Deployment/app.py
```

## Optional: Training with RealWaste

1. Download [RealWaste](https://archive.ics.uci.edu/dataset/908/realwaste) and extract it.
2. Validate readability, deduplicate against TrashNet (exact MD5 + perceptual dHash),
   group near-duplicates, and split 70/15/15 by cluster:

   ```powershell
   python src/prepare_realwaste.py "path\to\extracted\RealWaste"
   ```

3. Train fixed-split models (`Data/Test` and `Data/RealWaste/test` remain excluded):

   ```powershell
   python src/train_mobilenet.py --data trashnet
   python src/train_mobilenet.py --data combined
   ```

4. Evaluate every available model separately on each test set:

   ```powershell
   python src/evaluate_models.py
   ```

In `Deployment/app.py`, models are listed in priority order in the sidebar **Model** selector
(`mobilenetv2_combined.keras` → `mobilenetv2_trashnet_v2.keras` → `mobilenetv2_best.keras` →
`Baseline Custom CNN`). `mobilenetv2_combined.keras` is promoted as the default model with its
`0.50` confidence threshold loaded from `results/training_history_mobilenetv2_combined.json`, and
all four models remain selectable in the sidebar.

## Tests

```powershell
python test_baseline_smoke.py
python -m pytest tests test_baseline_smoke.py -v
```

## Historical Benchmark Results (`Data/Test`, 343 images)

| Model | Test Accuracy | Macro F1 | Notes |
|---|---:|---:|---|
| Baseline CNN (`weights/modelnew.h5`) | 53.35% | 44.16% | 0% recall on `trash` |
| MobileNetV2 (`models/mobilenetv2_best.keras`) | 76.09% | 69.78% | Verified test metrics in `results/verification/audit_metrics.json`; original validation split was faulty (340/437 leaked into train, `plastic` + `trash` only) |

Run `python src/evaluate_models.py` after training `mobilenetv2_trashnet_v2` or
`mobilenetv2_combined` to populate `results/evaluation/summary.csv` and `metrics.json`.

## Limitations

- Only six classes are predicted; wet food waste, sanitary waste, and special-care/e-waste
  items are still assigned one of the six labels and require manual verification.
- Single object per photo works best.
- RealWaste images reflect landfill/conveyor conditions; household camera accuracy requires
  separate real-world evaluation.
- Softmax confidence values are not calibrated probabilities.
- Local SQLite history (`history/predictions.db`) is ephemeral on stateless cloud hosts.
- Disposal guidance follows general SWM Rules, 2026 four-stream principles; local municipal
  rules always take precedence.

## Dataset Citation

S. Single, S. Iranmanesh and R. Raad, "RealWaste: A Novel Real-Life Data Set for Landfill
Waste Classification Using Deep Learning", *Information*, 2023. Licensed CC BY 4.0.
