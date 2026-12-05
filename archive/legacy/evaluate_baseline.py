"""
Baseline CNN Evaluation Script
Evaluates the pre-trained Smart Waste Segregation baseline model on Data/Test.
Computes accuracy, precision, recall, F1, confusion matrix, inference latency,
and saves all metrics into results/baseline/.
"""

import os
import sys
import time
import json
from pathlib import Path
import numpy as np
from PIL import Image

# Set environment
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '1'

import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout
from sklearn.metrics import classification_report, confusion_matrix, precision_recall_fscore_support, accuracy_score
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

def get_repo_root() -> Path:
    return Path(__file__).resolve().parent

def load_labels(labels_file: Path):
    if not labels_file.exists():
        raise FileNotFoundError(f"Labels file not found: {labels_file}")
    with open(labels_file, "r", encoding="utf-8") as f:
        labels = [line.strip() for line in f if line.strip()]
    return labels

def build_baseline_model():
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
    return model

def preprocess_image(img_path: Path):
    resample_filter = getattr(Image, 'Resampling', Image).LANCZOS
    with Image.open(img_path) as img:
        img_rgb = img.convert("RGB")
        resized = img_rgb.resize((300, 300), resample=resample_filter)
        arr = np.array(resized, dtype=np.float32) / 255.0
    return arr

def run_evaluation():
    repo_root = get_repo_root()
    data_test_dir = repo_root / "Data" / "Test"
    data_train_dir = repo_root / "Data" / "Train"
    weights_path = repo_root / "weights" / "modelnew.h5"
    labels_path = repo_root / "Labels.txt"
    results_dir = repo_root / "results" / "baseline"
    results_dir.mkdir(parents=True, exist_ok=True)

    print("=== Starting Baseline Evaluation ===")
    print(f"Repository Root: {repo_root}")
    print(f"Test Data Directory: {data_test_dir}")
    print(f"Weights Path: {weights_path}")

    # 1. Verify files and classes
    if not weights_path.exists():
        raise FileNotFoundError(f"Model weights file not found: {weights_path}")
    
    labels = load_labels(labels_path)
    label_to_idx = {name: i for i, name in enumerate(labels)}
    idx_to_label = {i: name for i, name in enumerate(labels)}
    print(f"Target Labels ({len(labels)}): {labels}")

    test_classes = sorted([d.name for d in data_test_dir.iterdir() if d.is_dir()])
    train_classes = sorted([d.name for d in data_train_dir.iterdir() if d.is_dir()])
    print(f"Test split classes found: {test_classes}")
    print(f"Train split classes found: {train_classes}")

    if test_classes != labels or train_classes != labels:
        raise ValueError(f"Class mismatch! Labels: {labels}, Test dirs: {test_classes}, Train dirs: {train_classes}")

    # 2. Collect test samples
    test_samples = []
    for class_name in labels:
        class_dir = data_test_dir / class_name
        files = sorted(list(class_dir.glob("*.jpg")) + list(class_dir.glob("*.png")) + list(class_dir.glob("*.jpeg")))
        for f in files:
            test_samples.append((f, label_to_idx[class_name], class_name))
    
    print(f"Total test samples gathered: {len(test_samples)}")

    # 3. Build model and load weights
    model = build_baseline_model()
    model.load_weights(str(weights_path))
    model_size_bytes = weights_path.stat().st_size
    model_size_mb = model_size_bytes / (1024 * 1024)
    total_params = int(model.count_params())
    print(f"Model loaded successfully. Total parameters: {total_params:,}. Weights file size: {model_size_mb:.2f} MB")

    # Warmup prediction
    warmup_input = np.zeros((1, 300, 300, 3), dtype=np.float32)
    _ = model.predict(warmup_input, verbose=0)

    # 4. Run inference across test set
    y_true = []
    y_pred = []
    y_probs = []
    latencies_ms = []
    sample_records = []

    print("\nRunning inference on test dataset...")
    for idx, (img_path, true_label_idx, true_label_name) in enumerate(test_samples):
        img_arr = preprocess_image(img_path)
        img_batch = np.expand_dims(img_arr, axis=0)

        t0 = time.perf_counter()
        probs = model.predict(img_batch, verbose=0)[0]
        t1 = time.perf_counter()

        latency_ms = (t1 - t0) * 1000.0
        latencies_ms.append(latency_ms)

        pred_idx = int(np.argmax(probs))
        pred_label_name = idx_to_label[pred_idx]
        conf = float(probs[pred_idx])

        y_true.append(true_label_idx)
        y_pred.append(pred_idx)
        y_probs.append([float(p) for p in probs])

        sample_records.append({
            "filename": img_path.name,
            "relative_path": str(img_path.relative_to(repo_root)),
            "true_label": true_label_name,
            "true_idx": true_label_idx,
            "pred_label": pred_label_name,
            "pred_idx": pred_idx,
            "confidence": conf,
            "is_correct": bool(pred_idx == true_label_idx),
            "latency_ms": latency_ms,
            "probabilities": [float(p) for p in probs]
        })

    # 5. Compute evaluation metrics
    acc = float(accuracy_score(y_true, y_pred))
    p_macro, r_macro, f1_macro, _ = precision_recall_fscore_support(y_true, y_pred, average='macro', zero_division=0)
    p_weighted, r_weighted, f1_weighted, _ = precision_recall_fscore_support(y_true, y_pred, average='weighted', zero_division=0)
    
    per_class_p, per_class_r, per_class_f1, per_class_support = precision_recall_fscore_support(
        y_true, y_pred, labels=list(range(len(labels))), average=None, zero_division=0
    )

    per_class_metrics = {}
    for i, name in enumerate(labels):
        per_class_metrics[name] = {
            "precision": float(per_class_p[i]),
            "recall": float(per_class_r[i]),
            "f1_score": float(per_class_f1[i]),
            "support": int(per_class_support[i])
        }

    cm = confusion_matrix(y_true, y_pred, labels=list(range(len(labels))))
    report_text = classification_report(y_true, y_pred, target_names=labels, digits=4, zero_division=0)

    # Latency statistics
    lat_mean = float(np.mean(latencies_ms))
    lat_median = float(np.median(latencies_ms))
    lat_p95 = float(np.percentile(latencies_ms, 95))
    lat_min = float(np.min(latencies_ms))
    lat_max = float(np.max(latencies_ms))

    metrics = {
        "model_name": "Baseline Custom CNN",
        "weights_file": "weights/modelnew.h5",
        "model_file_size_bytes": model_size_bytes,
        "model_file_size_mb": round(model_size_mb, 2),
        "total_parameters": total_params,
        "input_shape": [300, 300, 3],
        "test_samples_count": len(test_samples),
        "accuracy": round(acc, 4),
        "macro_precision": round(float(p_macro), 4),
        "macro_recall": round(float(r_macro), 4),
        "macro_f1": round(float(f1_macro), 4),
        "weighted_precision": round(float(p_weighted), 4),
        "weighted_recall": round(float(r_weighted), 4),
        "weighted_f1": round(float(f1_weighted), 4),
        "per_class": per_class_metrics,
        "latency_ms": {
            "mean": round(lat_mean, 2),
            "median": round(lat_median, 2),
            "p95": round(lat_p95, 2),
            "min": round(lat_min, 2),
            "max": round(lat_max, 2)
        }
    }

    print("\n=== Evaluation Results ===")
    print(f"Accuracy:        {acc * 100:.2f}%")
    print(f"Macro Precision: {p_macro * 100:.2f}%")
    print(f"Macro Recall:    {r_macro * 100:.2f}%")
    print(f"Macro F1-Score:  {f1_macro * 100:.2f}%")
    print(f"Mean Latency:    {lat_mean:.2f} ms/image")
    print("\nClassification Report:\n" + report_text)
    print("Confusion Matrix:\n", cm)

    # 6. Save artifacts
    metrics_path = results_dir / "metrics.json"
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    report_path = results_dir / "classification_report.txt"
    with open(report_path, "w", encoding="utf-8") as f:
        f.write(report_text)

    cm_json_path = results_dir / "confusion_matrix.json"
    with open(cm_json_path, "w", encoding="utf-8") as f:
        json.dump({
            "labels": labels,
            "matrix": cm.tolist()
        }, f, indent=2)

    predictions_path = results_dir / "predictions.json"
    with open(predictions_path, "w", encoding="utf-8") as f:
        json.dump(sample_records, f, indent=2)

    # Generate Confusion Matrix Plot
    fig, ax = plt.subplots(figsize=(7, 6))
    im = ax.imshow(cm, interpolation='nearest', cmap=plt.cm.Blues)
    ax.figure.colorbar(im, ax=ax)
    ax.set(
        xticks=np.arange(cm.shape[1]),
        yticks=np.arange(cm.shape[0]),
        xticklabels=labels,
        yticklabels=labels,
        title="Baseline Custom CNN Confusion Matrix",
        ylabel="True Category",
        xlabel="Predicted Category"
    )
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right", rotation_mode="anchor")

    thresh = cm.max() / 2.0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, format(cm[i, j], 'd'),
                    ha="center", va="center",
                    color="white" if cm[i, j] > thresh else "black")
    fig.tight_layout()
    cm_plot_path = results_dir / "confusion_matrix.png"
    plt.savefig(cm_plot_path, dpi=200)
    plt.close()

    print(f"\nArtifacts saved successfully to {results_dir}:")
    print(f" - {metrics_path}")
    print(f" - {report_path}")
    print(f" - {cm_json_path}")
    print(f" - {cm_plot_path}")
    print(f" - {predictions_path}")
    print("=== Evaluation Complete ===")

if __name__ == "__main__":
    run_evaluation()
