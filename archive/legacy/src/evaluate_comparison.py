"""
Fair Model Comparison Evaluation Script
Smart Waste Segregation Project: Baseline CNN vs MobileNetV2 Transfer Learning

Evaluates both models on the EXACT same 343 test images from Data/Test under
identical CPU measurement conditions.
Computes:
- Overall Accuracy
- Macro & Weighted Precision, Recall, F1
- Per-class metrics (with focus on underrepresented 'trash' class)
- Confusion Matrices (side-by-side plot)
- Inference Latencies (Warmup + per-sample CPU timing)
- Model size and parameter counts
Outputs results to results/model_comparison/.
"""

import os
import sys
import time
import json
from pathlib import Path
import numpy as np
from PIL import Image

os.environ['TF_ENABLE_ONEDNN_OPTS'] = '1'

import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout
from sklearn.metrics import classification_report, confusion_matrix, precision_recall_fscore_support, accuracy_score
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

REPO_ROOT = Path(__file__).resolve().parent.parent
LABELS_PATH = REPO_ROOT / "Labels.txt"
DATA_TEST_DIR = REPO_ROOT / "Data" / "Test"
BASELINE_WEIGHTS = REPO_ROOT / "weights" / "modelnew.h5"
MOBILENET_MODEL = REPO_ROOT / "models" / "mobilenetv2_best.keras"
OUTPUT_DIR = REPO_ROOT / "results" / "model_comparison"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

def load_labels():
    with open(LABELS_PATH, "r", encoding="utf-8") as f:
        return [line.strip() for line in f if line.strip()]

def load_baseline_cnn():
    model = Sequential([
        Conv2D(32, kernel_size=(3, 3), padding='same', input_shape=(300, 300, 3), activation='relu'),
        MaxPooling2D(pool_size=2),
        Conv2D(64, kernel_size=(3, 3), padding='same', activation='relu'),
        MaxPooling2D(pool_size=2),
        Conv2D(32, kernel_size=(3, 3), padding='same', activation='relu'),
        MaxPooling2D(pool_size=2),
        Flatten(),
        Dense(64, activation='relu'),
        Dropout(0.2),
        Dense(32, activation='relu'),
        Dropout(0.2),
        Dense(6, activation='softmax')
    ])
    model.compile(optimizer='adam', loss='sparse_categorical_crossentropy', metrics=['accuracy'])
    model.load_weights(str(BASELINE_WEIGHTS))
    return model

def load_mobilenetv2():
    if not MOBILENET_MODEL.exists():
        raise FileNotFoundError(f"MobileNetV2 model not found at {MOBILENET_MODEL}. Please train it first.")
    model = tf.keras.models.load_model(str(MOBILENET_MODEL))
    return model

def preprocess_cnn(img_path: Path):
    resample_filter = getattr(Image, 'Resampling', Image).LANCZOS
    with Image.open(img_path) as img:
        img_rgb = img.convert("RGB")
        resized = img_rgb.resize((300, 300), resample=resample_filter)
        arr = np.array(resized, dtype=np.float32) / 255.0
    return arr

def preprocess_mobilenet(img_path: Path):
    resample_filter = getattr(Image, 'Resampling', Image).LANCZOS
    with Image.open(img_path) as img:
        img_rgb = img.convert("RGB")
        resized = img_rgb.resize((224, 224), resample=resample_filter)
        # Model contains internal Rescaling layer (scale=1/127.5, offset=-1)
        arr = np.array(resized, dtype=np.float32)
    return arr

def benchmark_model(name, model, test_samples, preprocess_fn, input_shape):
    print(f"\n--- Benchmarking {name} ---")
    # Warmup
    warmup_arr = np.zeros((1, *input_shape), dtype=np.float32)
    for _ in range(10):
        _ = model.predict(warmup_arr, verbose=0)

    # Pre-load all preprocessed images into memory so latency isolates inference timing
    preprocessed_batches = []
    y_true = []
    for img_path, label_idx, _ in test_samples:
        arr = preprocess_fn(img_path)
        batch = np.expand_dims(arr, axis=0)
        preprocessed_batches.append(batch)
        y_true.append(label_idx)

    # Timed inference
    y_pred = []
    y_probs = []
    latencies_ms = []

    for batch in preprocessed_batches:
        t0 = time.perf_counter()
        probs = model.predict(batch, verbose=0)[0]
        t1 = time.perf_counter()

        latencies_ms.append((t1 - t0) * 1000.0)
        pred_idx = int(np.argmax(probs))
        y_pred.append(pred_idx)
        y_probs.append(probs)

    lat_mean = float(np.mean(latencies_ms))
    lat_median = float(np.median(latencies_ms))
    lat_p95 = float(np.percentile(latencies_ms, 95))

    return y_true, y_pred, y_probs, latencies_ms, {
        "mean_latency_ms": round(lat_mean, 2),
        "median_latency_ms": round(lat_median, 2),
        "p95_latency_ms": round(lat_p95, 2)
    }

def run_comparison():
    labels = load_labels()
    print(f"Verified Labels ({len(labels)}): {labels}")

    # Gather test samples
    test_samples = []
    for idx, class_name in enumerate(labels):
        class_dir = DATA_TEST_DIR / class_name
        files = sorted(list(class_dir.glob("*.jpg")) + list(class_dir.glob("*.png")) + list(class_dir.glob("*.jpeg")))
        for f in files:
            test_samples.append((f, idx, class_name))
    print(f"Total test samples: {len(test_samples)}")

    # Load models
    print("Loading Baseline CNN...")
    cnn_model = load_baseline_cnn()
    cnn_size_mb = BASELINE_WEIGHTS.stat().st_size / (1024 * 1024)

    print("Loading MobileNetV2...")
    mobilenet_model = load_mobilenetv2()
    mobilenet_size_mb = MOBILENET_MODEL.stat().st_size / (1024 * 1024)

    # Benchmark Baseline CNN
    y_true_cnn, y_pred_cnn, y_probs_cnn, lats_cnn, lat_stats_cnn = benchmark_model(
        "Baseline Custom CNN", cnn_model, test_samples, preprocess_cnn, (300, 300, 3)
    )

    # Benchmark MobileNetV2
    y_true_mb, y_pred_mb, y_probs_mb, lats_mb, lat_stats_mb = benchmark_model(
        "MobileNetV2 Transfer Learning", mobilenet_model, test_samples, preprocess_mobilenet, (224, 224, 3)
    )

    # Assert ground truth equality
    assert y_true_cnn == y_true_mb

    # Compute metrics for Baseline CNN
    acc_cnn = accuracy_score(y_true_cnn, y_pred_cnn)
    p_m_cnn, r_m_cnn, f1_m_cnn, _ = precision_recall_fscore_support(y_true_cnn, y_pred_cnn, average='macro', zero_division=0)
    p_w_cnn, r_w_cnn, f1_w_cnn, _ = precision_recall_fscore_support(y_true_cnn, y_pred_cnn, average='weighted', zero_division=0)
    per_p_cnn, per_r_cnn, per_f1_cnn, per_sup = precision_recall_fscore_support(y_true_cnn, y_pred_cnn, average=None, zero_division=0)
    cm_cnn = confusion_matrix(y_true_cnn, y_pred_cnn, labels=list(range(len(labels))))

    # Compute metrics for MobileNetV2
    acc_mb = accuracy_score(y_true_mb, y_pred_mb)
    p_m_mb, r_m_mb, f1_m_mb, _ = precision_recall_fscore_support(y_true_mb, y_pred_mb, average='macro', zero_division=0)
    p_w_mb, r_w_mb, f1_w_mb, _ = precision_recall_fscore_support(y_true_mb, y_pred_mb, average='weighted', zero_division=0)
    per_p_mb, per_r_mb, per_f1_mb, _ = precision_recall_fscore_support(y_true_mb, y_pred_mb, average=None, zero_division=0)
    cm_mb = confusion_matrix(y_true_mb, y_pred_mb, labels=list(range(len(labels))))

    # Per-class summary
    per_class_data = []
    for i, cname in enumerate(labels):
        per_class_data.append({
            "class": cname,
            "support": int(per_sup[i]),
            "cnn_precision": round(float(per_p_cnn[i]), 4),
            "cnn_recall": round(float(per_r_cnn[i]), 4),
            "cnn_f1": round(float(per_f1_cnn[i]), 4),
            "mobilenet_precision": round(float(per_p_mb[i]), 4),
            "mobilenet_recall": round(float(per_r_mb[i]), 4),
            "mobilenet_f1": round(float(per_f1_mb[i]), 4),
            "f1_delta": round(float(per_f1_mb[i] - per_f1_cnn[i]), 4)
        })

    # Global summary dictionary
    comparison_summary = {
        "dataset": {
            "name": "TrashNet Split",
            "test_sample_count": len(test_samples),
            "classes": labels
        },
        "models": {
            "Baseline_Custom_CNN": {
                "parameters_total": int(cnn_model.count_params()),
                "file_size_mb": round(cnn_size_mb, 2),
                "input_resolution": [300, 300, 3],
                "accuracy": round(float(acc_cnn), 4),
                "macro_precision": round(float(p_m_cnn), 4),
                "macro_recall": round(float(r_m_cnn), 4),
                "macro_f1": round(float(f1_m_cnn), 4),
                "weighted_f1": round(float(f1_w_cnn), 4),
                "latency_cpu_ms": lat_stats_cnn
            },
            "MobileNetV2_Transfer_Learning": {
                "parameters_total": int(mobilenet_model.count_params()),
                "file_size_mb": round(mobilenet_size_mb, 2),
                "input_resolution": [224, 224, 3],
                "accuracy": round(float(acc_mb), 4),
                "macro_precision": round(float(p_m_mb), 4),
                "macro_recall": round(float(r_m_mb), 4),
                "macro_f1": round(float(f1_m_mb), 4),
                "weighted_f1": round(float(f1_w_mb), 4),
                "latency_cpu_ms": lat_stats_mb
            }
        },
        "per_class": per_class_data
    }

    # Save JSON metrics
    with open(OUTPUT_DIR / "comparison_metrics.json", "w", encoding="utf-8") as f:
        json.dump(comparison_summary, f, indent=2)

    # Save CSV comparison table
    csv_lines = [
        "Metric,Baseline Custom CNN,MobileNetV2 Transfer Learning,Delta (Absolute)",
        f"Accuracy,{acc_cnn*100:.2f}%,{acc_mb*100:.2f}%,{(acc_mb - acc_cnn)*100:+.2f}%",
        f"Macro Precision,{p_m_cnn*100:.2f}%,{p_m_mb*100:.2f}%,{(p_m_mb - p_m_cnn)*100:+.2f}%",
        f"Macro Recall,{r_m_cnn*100:.2f}%,{r_m_mb*100:.2f}%,{(r_m_mb - r_m_cnn)*100:+.2f}%",
        f"Macro F1-Score,{f1_m_cnn*100:.2f}%,{f1_m_mb*100:.2f}%,{(f1_m_mb - f1_m_cnn)*100:+.2f}%",
        f"Weighted F1-Score,{f1_w_cnn*100:.2f}%,{f1_w_mb*100:.2f}%,{(f1_w_mb - f1_w_cnn)*100:+.2f}%",
        f"Mean CPU Latency,{lat_stats_cnn['mean_latency_ms']:.2f} ms,{lat_stats_mb['mean_latency_ms']:.2f} ms,{lat_stats_mb['mean_latency_ms'] - lat_stats_cnn['mean_latency_ms']:+.2f} ms",
        f"Median CPU Latency,{lat_stats_cnn['median_latency_ms']:.2f} ms,{lat_stats_mb['median_latency_ms']:.2f} ms,{lat_stats_mb['median_latency_ms'] - lat_stats_cnn['median_latency_ms']:+.2f} ms",
        f"Model File Size,{cnn_size_mb:.2f} MB,{mobilenet_size_mb:.2f} MB,{mobilenet_size_mb - cnn_size_mb:+.2f} MB",
        f"Parameter Count,{cnn_model.count_params():,},{mobilenet_model.count_params():,},{mobilenet_model.count_params() - cnn_model.count_params():+,}"
    ]
    with open(OUTPUT_DIR / "comparison_table.csv", "w", encoding="utf-8") as f:
        f.write("\n".join(csv_lines))

    # Save per-class CSV
    per_class_csv = ["Category,Support,CNN Precision,CNN Recall,CNN F1,MobileNet Precision,MobileNet Recall,MobileNet F1,F1 Delta"]
    for d in per_class_data:
        per_class_csv.append(f"{d['class']},{d['support']},{d['cnn_precision']*100:.1f}%,{d['cnn_recall']*100:.1f}%,{d['cnn_f1']*100:.1f}%,{d['mobilenet_precision']*100:.1f}%,{d['mobilenet_recall']*100:.1f}%,{d['mobilenet_f1']*100:.1f}%,{d['f1_delta']*100:+.1f}%")
    with open(OUTPUT_DIR / "per_class_comparison.csv", "w", encoding="utf-8") as f:
        f.write("\n".join(per_class_csv))

    # Save classification reports text
    rep_cnn = classification_report(y_true_cnn, y_pred_cnn, target_names=labels, digits=4, zero_division=0)
    rep_mb = classification_report(y_true_mb, y_pred_mb, target_names=labels, digits=4, zero_division=0)
    with open(OUTPUT_DIR / "classification_reports.txt", "w", encoding="utf-8") as f:
        f.write("=== BASELINE CUSTOM CNN ===\n" + rep_cnn + "\n\n=== MOBILENETV2 TRANSFER LEARNING ===\n" + rep_mb)

    # Plot Side-by-Side Confusion Matrices
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))

    im1 = ax1.imshow(cm_cnn, interpolation='nearest', cmap=plt.cm.Blues)
    ax1.set_title("Baseline Custom CNN (Acc: {:.1f}%)".format(acc_cnn * 100))
    ax1.set(xticks=np.arange(len(labels)), yticks=np.arange(len(labels)),
            xticklabels=labels, yticklabels=labels,
            ylabel="True Category", xlabel="Predicted Category")
    plt.setp(ax1.get_xticklabels(), rotation=45, ha="right")
    for i in range(len(labels)):
        for j in range(len(labels)):
            ax1.text(j, i, str(cm_cnn[i, j]), ha="center", va="center",
                     color="white" if cm_cnn[i, j] > cm_cnn.max()/2 else "black")

    im2 = ax2.imshow(cm_mb, interpolation='nearest', cmap=plt.cm.Greens)
    ax2.set_title("MobileNetV2 Transfer Learning (Acc: {:.1f}%)".format(acc_mb * 100))
    ax2.set(xticks=np.arange(len(labels)), yticks=np.arange(len(labels)),
            xticklabels=labels, yticklabels=labels,
            ylabel="True Category", xlabel="Predicted Category")
    plt.setp(ax2.get_xticklabels(), rotation=45, ha="right")
    for i in range(len(labels)):
        for j in range(len(labels)):
            ax2.text(j, i, str(cm_mb[i, j]), ha="center", va="center",
                     color="white" if cm_mb[i, j] > cm_mb.max()/2 else "black")

    fig.tight_layout()
    plt.savefig(OUTPUT_DIR / "confusion_matrices.png", dpi=200)
    plt.close()

    print("\n" + "="*50)
    print("COMPARATIVE EVALUATION SUMMARY")
    print("="*50)
    print(f"Accuracy:        CNN {acc_cnn*100:.2f}%  vs  MobileNetV2 {acc_mb*100:.2f}%  (Delta: {(acc_mb-acc_cnn)*100:+.2f}%)")
    print(f"Macro F1-Score:  CNN {f1_m_cnn*100:.2f}%  vs  MobileNetV2 {f1_m_mb*100:.2f}%  (Delta: {(f1_m_mb-f1_m_cnn)*100:+.2f}%)")
    print(f"Weighted F1:     CNN {f1_w_cnn*100:.2f}%  vs  MobileNetV2 {f1_w_mb*100:.2f}%  (Delta: {(f1_w_mb-f1_w_cnn)*100:+.2f}%)")
    print(f"Mean Latency:    CNN {lat_stats_cnn['mean_latency_ms']}ms  vs  MobileNetV2 {lat_stats_mb['mean_latency_ms']}ms")
    print(f"Model Disk Size: CNN {cnn_size_mb:.2f}MB  vs  MobileNetV2 {mobilenet_size_mb:.2f}MB")
    print("="*50)
    print(f"Artifacts successfully saved to: {OUTPUT_DIR}")

if __name__ == "__main__":
    run_comparison()
