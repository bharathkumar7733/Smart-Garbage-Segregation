# Dataset Verification and RealWaste Preparation Report

**Branch:** `feature/realwaste-integration`  
**Repository:** `C:\smart-waste-segregation\Smart-Garbage-Segregation`  
**Date:** 2026-11-30

---

## 1. Executive Summary

- **Approved Duplicate Curation Applied (Non-Destructive):** Recorded your three approved cross-class duplicate decisions in [Data/curation_manifest.json](file:///C:/smart-waste-segregation/Smart-Garbage-Segregation/Data/curation_manifest.json) and integrated it into [src/common.py](file:///C:/smart-waste-segregation/Smart-Garbage-Segregation/src/common.py). Original files on disk remain **100% untouched** (`2,186` in `Data/Train`, `343` in `Data/Test`), while `metal91.jpg`, `glass176.jpg`, and `plastic332.jpg` are excluded from training/validation splits (`1,746` train / `437` val, `0` remaining conflicts).
- **UCI Download Diagnosed & Resolved via Official Author Mirror:** Diagnosed why `https://archive.ics.uci.edu/static/public/908/realwaste.zip` failed in Chrome and PowerShell (repeated TLS renegotiations, `Transfer-Encoding: chunked` without `Content-Length` or `Accept-Ranges`, mid-stream throttling down to ~2–8 KB/s causing `curl` timeout at 4.94 MB and hanging `Invoke-WebRequest`).
- **Official RealWaste Downloaded & Verified Outside Repository:** Downloaded the official first-author repository (`https://github.com/sam-single/realwaste`) resumably with per-file **Git blob SHA-1 verification** into `C:\Datasets\RealWaste\extracted\`, built and verified `C:\Datasets\RealWaste\realwaste-sam-single.zip` (`657.10 MB`, `zipfile.testzip() == None`), and verified all **4,752 images** across all **9 classes** (`0` unreadable, all `524x524` RGB `.jpg`).
- **Stopped Awaiting Approval:** `src/prepare_realwaste.py` has **not** been executed yet. Awaiting your approval before copying/splitting RealWaste into `Data/RealWaste/` and evaluating existing models on `Data/RealWaste/test`.

---

## 2. Approved Duplicate Resolution (`Data/Train`)

### Contact Sheet
- [docs/duplicate_pairs_contact_sheet.png](file:///C:/smart-waste-segregation/Smart-Garbage-Segregation/docs/duplicate_pairs_contact_sheet.png)

### Documented Curation Manifest (`Data/curation_manifest.json`)
All six files stay untouched on disk (`Data/Train/` remains `2,186` files); `src/common.py` reads [Data/curation_manifest.json](file:///C:/smart-waste-segregation/Smart-Garbage-Segregation/Data/curation_manifest.json) before splitting:

| Pair | Retained in Splits | Excluded from Splits (Preserved on Disk) | MD5 |
|---|---|---|---|
| **Pair 1** | `Data/Train/glass/glass115.jpg` (`glass`) | `Data/Train/metal/metal91.jpg` (`metal`) | `70df08c3ce6d55e25df4edbbe45e5fe3` |
| **Pair 2** | `Data/Train/plastic/plastic152.jpg` (`plastic`) | `Data/Train/glass/glass176.jpg` (`glass`) | `a2236bc6f8eae80bf7d6c5f259df8760` |
| **Pair 3** | `Data/Train/glass/glass389.jpg` (`glass`) | `Data/Train/plastic/plastic332.jpg` (`plastic`) | `e52ec9a8f6089b5780728b148c9f795e` |

### Verified Curated TrashNet Split Counts (`2,183` Total = `1,746` Train / `437` Val, `0` Conflicts)
- `cardboard`: 282 train / 70 val (`352` total)
- `glass`: 332 train / 83 val (`415` total — retains `glass115`, `glass389`; excludes `glass176`)
- `metal`: 287 train / 72 val (`359` total — excludes `metal91`)
- `paper`: 403 train / 101 val (`504` total)
- `plastic`: 340 train / 85 val (`425` total — retains `plastic152`; excludes `plastic332`)
- `trash`: 102 train / 26 val (`128` total)

---

## 3. UCI Download Troubleshooting & Legitimate Alternative Verification

### UCI Failure Diagnosis (`archive.ics.uci.edu/static/public/908/realwaste.zip`)
- **DNS Resolution:** Succeeds (`archive.ics.uci.edu` → CNAME `datalab-12.ics.uci.edu` → `128.195.10.252`).
- **TCP Port 443:** Connects (`TcpTestSucceeded: True`).
- **Exact HTTP / TLS Failure Observed:**
  - Server triggers repeated SSL/TLS renegotiations (`remote party requests renegotiation`).
  - Server responds `HTTP/1.1 200 OK` with `Transfer-Encoding: chunked`, **no `Content-Length`**, and **ignores `Range: bytes=0-4095`** (not resumable).
  - Transfer rate drops severely mid-stream (~2–8 KB/s), causing `curl` to time out (`Operation timed out after 25004 milliseconds with 4943059 bytes received`) and PowerShell `Invoke-WebRequest -Method Head -TimeoutSec 15` to hang indefinitely (>40s) — explaining both Chrome ("Network error", unresumable) and PowerShell failures.

### Alternative Source Verification & License Details
- **Selected Official Mirror:** `https://github.com/sam-single/realwaste` (maintained by **Sam Single**, first author of Single, Iranmanesh & Raad, *Information*, 2023, https://www.mdpi.com/2078-2489/14/12/633).
- **License Note:** The UCI catalog listing displays CC BY 4.0, whereas the first author's own `README.md` inside `sam-single/realwaste` explicitly specifies **CC BY-NC-SA 4.0** (Creative Commons Attribution-NonCommercial-ShareAlike 4.0 International — suitable for academic B.Tech research; non-commercial terms must be respected).
- **Why Not Other Mirrors:** Community Hugging Face mirror (`shahzaibvohra/realwaste`) flattens folder structure into `Class_N.jpg` files; `sam-single/realwaste` preserves the exact original 9-folder hierarchy and filenames without executing any repository code (`realwaste-research.ipynb` was intentionally excluded from download).

---

## 4. Downloaded Archive & Extracted Dataset Audit (`C:\Datasets\RealWaste\`)

- **Download Method:** Resumable per-file download from `raw.githubusercontent.com` (`Accept-Ranges: bytes`, `centralindia` / `cache-maa10248-MAA` CDN) verifying every file's byte count and **Git blob SHA-1** against `github_tree_manifest.json`.
- **Saved Outside Repository:**
  - Archive: `C:\Datasets\RealWaste\realwaste-sam-single.zip` (**657.10 MB**, `zipfile.ZipFile.testzip()` = `None` / OK)
  - Extracted dataset: `C:\Datasets\RealWaste\extracted\RealWaste\` (`4,752` images + `README.md` at `C:\Datasets\RealWaste\extracted\README.md`)

### Actual Extracted Folder Structure & Image Counts

| Extracted Folder | Image Count | Format | Resolution & Mode | Unreadable | Mapping in `prepare_realwaste.py` |
|---|---:|---|---|---:|---|
| `Cardboard` | 461 | `.jpg` | `524x524` RGB | 0 | `cardboard` (included) |
| `Food Organics` | 411 | `.jpg` | `524x524` RGB | 0 | **Excluded** |
| `Glass` | 420 | `.jpg` | `524x524` RGB | 0 | `glass` (included) |
| `Metal` | 790 | `.jpg` | `524x524` RGB | 0 | `metal` (included) |
| `Miscellaneous Trash` | 495 | `.jpg` | `524x524` RGB | 0 | `trash` (included) |
| `Paper` | 500 | `.jpg` | `524x524` RGB | 0 | `paper` (included) |
| `Plastic` | 921 | `.jpg` | `524x524` RGB | 0 | `plastic` (included) |
| `Textile Trash` | 318 | `.jpg` | `524x524` RGB | 0 | **Excluded** |
| `Vegetation` | 436 | `.jpg` | `524x524` RGB | 0 | **Excluded** |
| **Total Extracted** | **4,752** | `.jpg` | `524x524` RGB | **0** | **3,587 candidate images across 6 classes** |

*(Actual exact-duplicate and near-duplicate counts against TrashNet and within RealWaste will be computed and logged to `Data/RealWaste/prep_report.json` once you approve running `src/prepare_realwaste.py`.)*

---

## 5. Preservation & Verification Status

- `Data/Train/` (`2,186` `.jpg`) and `Data/Test/` (`343` `.jpg`) remain completely unmodified on disk.
- Checkpoints (`weights/modelnew.h5`, `models/mobilenetv2_best.keras`) and historical results (`results/baseline/`, `results/model_comparison/`, `results/verification/`) remain untouched.
- Automated test suite: **30/30 passed** in `pytest` (including `test_split_is_disjoint_stratified_and_applies_curation_manifest` verifying `Data/curation_manifest.json` keeps original files intact on disk while excluding `metal91.jpg`, `glass176.jpg`, and `plastic332.jpg`) and **6/6 passed** in `.venv` `test_baseline_smoke.py`.

---

## 6. Next Stage Commands (Waiting for Your Approval)

```powershell
cd C:\smart-waste-segregation\Smart-Garbage-Segregation

# 1. Prepare RealWaste into Data/RealWaste/{train,val,test} (70/15/15 cluster-safe split)
..\.venv\Scripts\python.exe src\prepare_realwaste.py "C:\Datasets\RealWaste\extracted\RealWaste"

# 2. Inspect deduplication & split stats
Get-Content Data\RealWaste\prep_report.json

# 3. Evaluate existing checkpoints (MobileNetV2 original + Baseline CNN) on BOTH Data/Test and RealWaste/test BEFORE retraining
..\.venv\Scripts\python.exe src\evaluate_models.py
```
