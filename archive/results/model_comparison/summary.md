# Model Comparison: Baseline Custom CNN vs. MobileNetV2 Transfer Learning

## 1. Experimental Overview
This study performs a strict, empirical head-to-head comparison between the original baseline Custom Sequential CNN ([weights/modelnew.h5](file:///c:/smart-waste-segregation/Smart-Garbage-Segregation/weights/modelnew.h5)) and our newly trained MobileNetV2 Transfer Learning model ([models/mobilenetv2_best.keras](file:///c:/smart-waste-segregation/Smart-Garbage-Segregation/models/mobilenetv2_best.keras)).

Both models were evaluated on the **exact same 343 held-out test images** from `Data/Test`.
- Training/Validation for MobileNetV2 used an 80/20 stratified split strictly from `Data/Train` with class weighting and augmentation.
- `Data/Test` was never seen during MobileNetV2 training or checkpoint selection.
- All CPU latency measurements were performed under identical conditions on the same host system, preceded by 10 warmup inferences, isolating computational inference time.

---

## 2. Comparative Benchmark Table

| Metric | Baseline Custom CNN | MobileNetV2 Transfer Learning | Delta (Absolute Gain) |
|---|---|---|---|
| **Overall Accuracy** | 53.35% (183/343) | **76.09% (261/343)** | **+22.74%** |
| **Macro Precision** | 46.07% | **70.33%** | **+24.26%** |
| **Macro Recall** | 43.92% | **75.46%** | **+31.54%** |
| **Macro F1-Score** | 44.16% | **69.78%** | **+25.62%** |
| **Weighted F1-Score** | 52.25% | **76.80%** | **+24.55%** |
| **Mean CPU Latency** | **101.12 ms/img** | 113.68 ms/img | +12.56 ms |
| **Median CPU Latency** | **100.18 ms/img** | 113.04 ms/img | +12.86 ms |
| **P95 Latency** | **111.45 ms/img** | 121.95 ms/img | +10.50 ms |
| **Model Disk Size** | 32.60 MB | **22.62 MB** | **-9.98 MB (-30.6%)** |
| **Total Parameters** | 2,843,910 | **2,422,726** | **-421,184 (-14.8%)** |

---

## 3. Per-Class Performance Breakdown

| Category | Test Support | Baseline CNN F1 | MobileNetV2 F1 | F1 Delta | MobileNetV2 Precision | MobileNetV2 Recall |
|---|---|---|---|---|---|---|
| **Cardboard** | 51 | 77.89% | **93.33%** | **+15.44%** | 90.74% | 96.08% |
| **Glass** | 85 | 46.45% | **80.00%** | **+33.55%** | 88.57% | 72.94% |
| **Metal** | 50 | 38.30% | **76.42%** | **+38.12%** | 64.38% | 94.00% |
| **Paper** | 90 | 67.26% | **84.71%** | **+17.45%** | 90.00% | 80.00% |
| **Plastic** | 58 | 35.05% | **52.63%** | **+17.58%** | 67.57% | 43.10% |
| **Trash** | 9 | 0.00% | **31.58%** | **+31.58%** | 20.69% | **66.67%** |

---

## 4. Key Engineering Insights

### 1. Which model performed better?
**MobileNetV2 Transfer Learning decisively outperformed the Baseline Custom CNN across all classification metrics**, achieving a **+22.74% increase in overall test accuracy** (76.09% vs. 53.35%) and a **+25.62% increase in Macro F1-score** (69.78% vs. 44.16%).

### 2. Underrepresented Trash Class Performance
- **Baseline CNN**: 0.00% Recall, 0.00% Precision, 0.00% F1. The baseline model failed to identify a single trash item among the test set.
- **MobileNetV2**: Recall jumped from **0% to 66.67%** (correctly identifying 6 out of the 9 test trash samples). F1-score rose to 31.58%.
- **Why this occurred**: MobileNetV2 benefited from ImageNet low-level semantic features combined with class-balanced weighting during cross-entropy loss calculation, allowing the gradient signal from rare trash instances to guide feature alignment.

### 3. Trade-offs: Accuracy, Disk Footprint, and Latency
- **Size Advantage**: MobileNetV2 is **30.6% smaller** on disk (22.62 MB vs 32.60 MB) because it uses inverted residuals and depthwise separable convolutions rather than large dense flattened layers.
- **Latency Trade-off**: The Baseline CNN is slightly faster on CPU (101.1 ms vs 113.7 ms per image, ~12.5 ms difference). The ~12 ms delta is negligible for interactive waste sorting and well worth the 22.7% accuracy improvement.

### 4. Critical Limitations of the Dataset & Test Set
- **Small Support on Minority Classes**: The test set contains only 9 samples of `trash` and 50 of `metal`. While the relative jump from 0% to 66.7% recall is statistically meaningful, individual misclassifications heavily swing percentage metrics on small cohorts.
- **Visual Similarity Between Glass & Plastic**: Transparent plastics and clear glassware exhibit similar specular highlights, creating mutual false positives. Additional multi-spectral or contextual cues would further enhance separation.
