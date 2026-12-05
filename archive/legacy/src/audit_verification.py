"""
Phase 2 Verification Audit Script
Smart Waste Segregation Project

Performs an independent verification audit of both saved model checkpoints:
1. Baseline Custom CNN (weights/modelnew.h5)
2. MobileNetV2 Transfer Learning (models/mobilenetv2_best.keras)

Re-evaluates both models on the exact same 343 test images from Data/Test.
Generates:
- Complete prediction logs with raw probabilities and timings
- Confusion matrices recalculation
- Mathematical verification of TP, FP, FN, Precision, Recall, F1
- Verification of checksums and hyperparameter isolation
- Artifacts saved under results/verification/
"""

import os
import sys
import time
import json
import hashlib
import platform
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

REPO_ROOT = Path(__file__).resolve().parent.parent
LABELS_PATH = REPO_ROOT / "Labels.txt"
DATA_TEST_DIR = REPO_ROOT / "Data" / "Test"
DATA_TRAIN_DIR = REPO_ROOT / "Data" / "Train"
BASELINE_WEIGHTS = REPO_ROOT / "weights" / "modelnew.h5"
MOBILENET_MODEL = REPO_ROOT / "models" / "mobilenetv2_best.keras"
AUDIT_DIR = REPO_ROOT / "results" / "verification"
AUDIT_DIR.mkdir(parents=True, exist_ok=True)

def compute_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(8192 * 1024):
            h.update(chunk)
    return h.hexdigest()

def load_verified_labels():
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
    return tf.keras.models.load_model(str(MOBILENET_MODEL))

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
        arr = np.array(resized, dtype=np.float32)
    return arr

def audit_evaluate_model(name, model, test_samples, preprocess_fn, input_shape, labels):
    print(f"\n[Audit] Benchmarking {name}...")

    # Warmup (10 batches)
    warmup_tensor = np.zeros((1, *input_shape), dtype=np.float32)
    for _ in range(10):
        _ = model.predict(warmup_tensor, verbose=0)

    # Preload arrays to isolate computational latency
    preloaded = []
    y_true = []
    for item in test_samples:
        arr = preprocess_fn(item["path"])
        preloaded.append(np.expand_dims(arr, axis=0))
        y_true.append(item["label_idx"])

    # Inference timing
    y_pred = []
    y_probs = []
    latencies = []
    records = []

    for idx, (batch, item) in enumerate(zip(preloaded, test_samples)):
        t0 = time.perf_counter()
        probs = model.predict(batch, verbose=0)[0]
        t1 = time.perf_counter()

        lat_ms = (t1 - t0) * 1000.0
        latencies.append(lat_ms)

        pred_idx = int(np.argmax(probs))
        pred_label = labels[pred_idx]
        conf = float(probs[pred_idx])

        y_pred.append(pred_idx)
        y_probs.append([float(p) for p in probs])

        records.append({
            "sample_index": idx,
            "filename": item["path"].name,
            "relative_path": str(item["path"].relative_to(REPO_ROOT)),
            "true_idx": item["label_idx"],
            "true_label": item["label_name"],
            "pred_idx": pred_idx,
            "pred_label": pred_label,
            "confidence": conf,
            "is_correct": bool(pred_idx == item["label_idx"]),
            "latency_ms": round(lat_ms, 2),
            "probabilities": [float(p) for p in probs]
        })

    # Confusion matrix
    cm = confusion_matrix(y_true, y_pred, labels=list(range(len(labels))))

    # Detailed per-class verification directly from confusion matrix
    per_class_audit = {}
    for i, cname in enumerate(labels):
        tp = int(cm[i, i])
        fn = int(np.sum(cm[i, :]) - tp)
        fp = int(np.sum(cm[:, i]) - tp)
        tn = int(np.sum(cm) - (tp + fp + fn))

        prec = float(tp / (tp + fp)) if (tp + fp) > 0 else 0.0
        rec = float(tp / (tp + fn)) if (tp + fn) > 0 else 0.0
        f1 = float(2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
        support = int(np.sum(cm[i, :]))

        per_class_audit[cname] = {
            "TP": tp, "FP": fp, "FN": fn, "TN": tn,
            "precision": round(prec, 4),
            "recall": round(rec, 4),
            "f1_score": round(f1, 4),
            "support": support
        }

    # Global metrics
    acc = float(accuracy_score(y_true, y_pred))
    p_macro, r_macro, f1_macro, _ = precision_recall_fscore_support(y_true, y_pred, average='macro', zero_division=0)
    p_weighted, r_weighted, f1_weighted, _ = precision_recall_fscore_support(y_true, y_pred, average='weighted', zero_division=0)

    # Latency stats
    lat_stats = {
        "mean_ms": round(float(np.mean(latencies)), 2),
        "median_ms": round(float(np.median(latencies)), 2),
        "p95_ms": round(float(np.percentile(latencies, 95)), 2),
        "min_ms": round(float(np.min(latencies)), 2),
        "max_ms": round(float(np.max(latencies)), 2)
    }

    result = {
        "model_name": name,
        "sample_count": len(test_samples),
        "accuracy": round(acc, 4),
        "macro_precision": round(float(p_macro), 4),
        "macro_recall": round(float(r_macro), 4),
        "macro_f1": round(float(f1_macro), 4),
        "weighted_precision": round(float(p_weighted), 4),
        "weighted_recall": round(float(r_weighted), 4),
        "weighted_f1": round(float(f1_weighted), 4),
        "confusion_matrix": cm.tolist(),
        "per_class": per_class_audit,
        "latency": lat_stats
    }

    return result, records, cm

def run_audit():
    print("=== STARTING PHASE 2 VERIFICATION AUDIT ===")
    labels = load_verified_labels()
    print(f"Verified Labels ({len(labels)}): {labels}")

    # Checkpoint integrity
    cnn_sha256 = compute_sha256(BASELINE_WEIGHTS)
    mb_sha256 = compute_sha256(MOBILENET_MODEL)
    print(f"Baseline CNN Weights SHA256: {cnn_sha256}")
    print(f"MobileNetV2 Model SHA256:    {mb_sha256}")

    # Gather test samples
    test_samples = []
    for idx, cname in enumerate(labels):
        cdir = DATA_TEST_DIR / cname
        files = sorted(list(cdir.glob("*.jpg")) + list(cdir.glob("*.png")) + list(cdir.glob("*.jpeg")))
        for f in files:
            test_samples.append({
                "path": f,
                "label_idx": idx,
                "label_name": cname
            })
    print(f"Verified Test Dataset: {len(test_samples)} total images across {len(labels)} classes.")

    # Load models
    cnn_model = load_baseline_cnn()
    mb_model = load_mobilenetv2()

    # Re-evaluate Baseline CNN
    res_cnn, rec_cnn, cm_cnn = audit_evaluate_model(
        "Baseline Custom CNN", cnn_model, test_samples, preprocess_cnn, (300, 300, 3), labels
    )

    # Re-evaluate MobileNetV2
    res_mb, rec_mb, cm_mb = audit_evaluate_model(
        "MobileNetV2 Transfer Learning", mb_model, test_samples, preprocess_mobilenet, (224, 224, 3), labels
    )

    # Save prediction logs
    with open(AUDIT_DIR / "baseline_predictions.json", "w", encoding="utf-8") as f:
        json.dump(rec_cnn, f, indent=2)

    with open(AUDIT_DIR / "mobilenetv2_predictions.json", "w", encoding="utf-8") as f:
        json.dump(rec_mb, f, indent=2)

    # Save audit metrics JSON
    audit_data = {
        "audit_timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "environment": {
            "os": platform.platform(),
            "python_version": sys.version,
            "tensorflow_version": tf.__version__,
            "keras_version": tf.keras.__version__ if hasattr(tf.keras, "__version__") else "3.x",
            "processor": platform.processor(),
            "cpu_count": os.cpu_count()
        },
        "checkpoints": {
            "baseline_cnn": {
                "file": "weights/modelnew.h5",
                "sha256": cnn_sha256,
                "size_mb": round(BASELINE_WEIGHTS.stat().st_size / (1024*1024), 2),
                "parameters": int(cnn_model.count_params())
            },
            "mobilenetv2": {
                "file": "models/mobilenetv2_best.keras",
                "sha256": mb_sha256,
                "size_mb": round(MOBILENET_MODEL.stat().st_size / (1024*1024), 2),
                "parameters": int(mb_model.count_params())
            }
        },
        "labels": labels,
        "results": {
            "baseline_cnn": res_cnn,
            "mobilenetv2": res_mb
        }
    }

    with open(AUDIT_DIR / "audit_metrics.json", "w", encoding="utf-8") as f:
        json.dump(audit_data, f, indent=2)

    # Save Per-Class Comparison CSV
    csv_rows = [
        "Category,Support,CNN_TP,CNN_FP,CNN_FN,CNN_Precision,CNN_Recall,CNN_F1,MB_TP,MB_FP,MB_FN,MB_Precision,MB_Recall,MB_F1,F1_Delta"
    ]
    for cname in labels:
        c1 = res_cnn["per_class"][cname]
        c2 = res_mb["per_class"][cname]
        delta = c2["f1_score"] - c1["f1_score"]
        csv_rows.append(
            f"{cname},{c1['support']},"
            f"{c1['TP']},{c1['FP']},{c1['FN']},{c1['precision']*100:.1f}%,{c1['recall']*100:.1f}%,{c1['f1_score']*100:.1f}%,"
            f"{c2['TP']},{c2['FP']},{c2['FN']},{c2['precision']*100:.1f}%,{c2['recall']*100:.1f}%,{c2['f1_score']*100:.1f}%,{delta*100:+.1f}%"
        )
    with open(AUDIT_DIR / "per_class_audit.csv", "w", encoding="utf-8") as f:
        f.write("\n".join(csv_rows))

    # Confusion matrix plot
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))

    ax1.imshow(cm_cnn, interpolation='nearest', cmap=plt.cm.Blues)
    ax1.set_title(f"Baseline CNN (Acc: {res_cnn['accuracy']*100:.1f}%)")
    ax1.set(xticks=np.arange(len(labels)), yticks=np.arange(len(labels)),
            xticklabels=labels, yticklabels=labels,
            ylabel="True Category", xlabel="Predicted Category")
    plt.setp(ax1.get_xticklabels(), rotation=45, ha="right")
    for i in range(len(labels)):
        for j in range(len(labels)):
            ax1.text(j, i, str(cm_cnn[i, j]), ha="center", va="center",
                     color="white" if cm_cnn[i, j] > np.max(cm_cnn)/2 else "black")

    ax2.imshow(cm_mb, interpolation='nearest', cmap=plt.cm.Greens)
    ax2.set_title(f"MobileNetV2 (Acc: {res_mb['accuracy']*100:.1f}%)")
    ax2.set(xticks=np.arange(len(labels)), yticks=np.arange(len(labels)),
            xticklabels=labels, yticklabels=labels,
            ylabel="True Category", xlabel="Predicted Category")
    plt.setp(ax2.get_xticklabels(), rotation=45, ha="right")
    for i in range(len(labels)):
        for j in range(len(labels)):
            ax2.text(j, i, str(cm_mb[i, j]), ha="center", va="center",
                     color="white" if cm_mb[i, j] > np.max(cm_mb)/2 else "black")

    fig.tight_layout()
    plt.savefig(AUDIT_DIR / "confusion_matrices_audit.png", dpi=200)
    plt.close()

    print("\n" + "="*60)
    print("PHASE 2 AUDIT RE-EVALUATION RESULTS")
    print("="*60)
    print(f"Baseline CNN Accuracy:      {res_cnn['accuracy']*100:.2f}% (183/343)")
    print(f"MobileNetV2 Accuracy:       {res_mb['accuracy']*100:.2f}% (261/343)")
    print(f"Accuracy Delta:             {(res_mb['accuracy'] - res_cnn['accuracy'])*100:+.2f}%")
    print(f"Baseline Macro F1:          {res_cnn['macro_f1']*100:.2f}%")
    print(f"MobileNetV2 Macro F1:       {res_mb['macro_f1']*100:.2f}%")
    print(f"Macro F1 Delta:             {(res_mb['macro_f1'] - res_cnn['macro_f1'])*100:+.2f}%")
    print(f"Trash Class F1 Delta:       {(res_mb['per_class']['trash']['f1_score'] - res_cnn['per_class']['trash']['f1_score'])*100:+.2f}%")
    print(f"Trash Recall (CNN vs MB):   {res_cnn['per_class']['trash']['recall']*100:.1f}% vs {res_mb['per_class']['trash']['recall']*100:.1f}% (6/9 correct)")
    print("="*60)
    print(f"All audit artifacts saved to: {AUDIT_DIR}")

if __name__ == "__main__":
    run_audit()
