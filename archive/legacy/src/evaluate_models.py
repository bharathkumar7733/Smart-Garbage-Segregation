"""
Evaluate every available model on every available test set separately.

Usage (from the repository root):
    python src/evaluate_models.py

Output in results/evaluation/:
    metrics.json            (read by the app's dashboard)
    summary.csv
    predictions_*.csv
    confusion_*.png
"""

import csv
import json
import os
import sys
import time
from datetime import datetime
from pathlib import Path

os.environ["TF_ENABLE_ONEDNN_OPTS"] = "1"

SRC_DIR = Path(__file__).resolve().parent
REPO_ROOT = SRC_DIR.parent
DEPLOYMENT_DIR = REPO_ROOT / "Deployment"
for p in (str(SRC_DIR), str(DEPLOYMENT_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

import numpy as np

from common import (
    MODELS_DIR,
    REALWASTE_DIR,
    RESULTS_DIR,
    TRASHNET_TEST,
    compute_metrics,
    list_samples,
    load_labels,
    threshold_table,
)
from inference import discover_models, open_image_path, preprocess_baseline, preprocess_mobilenet
from utils import load_baseline_model

OUTPUT_DIR = RESULTS_DIR / "evaluation"
WEIGHTS_DIR = REPO_ROOT / "weights"
TEST_SETS = {"TrashNet test": TRASHNET_TEST, "RealWaste test": REALWASTE_DIR / "test"}
BATCH_SIZE = 32
LATENCY_SAMPLES = 50


def available_models():
    """Yield (key, display name, file path, loader, preprocess function)."""
    import tensorflow as tf

    for entry in discover_models(MODELS_DIR, weights_dir=WEIGHTS_DIR):
        key = entry["key"]
        name = entry["name"]
        path = entry["path"]
        if entry["model_type"] == "baseline":
            yield key, name, path, (lambda p=path: load_baseline_model(p)), preprocess_baseline
        else:
            yield key, name, path, (lambda p=path: tf.keras.models.load_model(str(p))), preprocess_mobilenet


def load_batch(samples, preprocess_fn):
    arrays = []
    for path, _ in samples:
        img = open_image_path(path)
        arrays.append(preprocess_fn(img))
    return np.stack(arrays)


def predict_all(model, samples, preprocess_fn):
    outputs = []
    for start in range(0, len(samples), BATCH_SIZE):
        batch = load_batch(samples[start:start + BATCH_SIZE], preprocess_fn)
        outputs.append(model.predict_on_batch(batch))
    return np.concatenate(outputs)


def median_latency_ms(model, samples, preprocess_fn):
    """Single-image prediction time, excluding image loading."""
    batch = load_batch(samples[:LATENCY_SAMPLES], preprocess_fn)
    for _ in range(5):
        model.predict(batch[:1], verbose=0)
    times = []
    for i in range(len(batch)):
        t0 = time.perf_counter()
        model.predict(batch[i:i + 1], verbose=0)
        times.append((time.perf_counter() - t0) * 1000)
    return float(np.median(times))


def save_confusion_png(matrix, labels, title, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    matrix = np.array(matrix)
    fig, ax = plt.subplots(figsize=(7, 6))
    ax.imshow(matrix, cmap="Blues")
    ax.set(
        xticks=range(len(labels)),
        yticks=range(len(labels)),
        xticklabels=labels,
        yticklabels=labels,
        xlabel="Predicted",
        ylabel="True",
        title=title,
    )
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right")
    for i in range(len(labels)):
        for j in range(len(labels)):
            ax.text(
                j,
                i,
                int(matrix[i, j]),
                ha="center",
                va="center",
                color="white" if matrix[i, j] > matrix.max() / 2 else "black",
            )
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def main():
    labels = load_labels()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    test_sets = {name: list_samples(folder, labels) for name, folder in TEST_SETS.items() if folder.is_dir()}
    if not test_sets:
        raise SystemExit("No test folders found.")
    if "RealWaste test" not in test_sets:
        print("Note: Data/RealWaste/test not found, so only TrashNet test is evaluated.")

    runs = []
    for key, name, path, loader, preprocess_fn in available_models():
        print(f"\nLoading {name} ({path.name})...")
        model = loader()
        for set_name, samples in test_sets.items():
            probs = predict_all(model, samples, preprocess_fn)
            y_true = [y for _, y in samples]
            y_pred = probs.argmax(axis=1).tolist()
            confidences = probs.max(axis=1).tolist()
            correct = [t == p for t, p in zip(y_true, y_pred)]
            run = {
                "model_key": key,
                "model_name": name,
                "test_set": set_name,
                "n": len(samples),
                "file_size_mb": round(path.stat().st_size / 1024 ** 2, 2),
                "latency_ms_median": round(median_latency_ms(model, samples, preprocess_fn), 2),
                **compute_metrics(y_true, y_pred, labels),
                "thresholds": threshold_table(confidences, correct),
            }
            runs.append(run)
            print(f"  {set_name}: accuracy {run['accuracy']:.2%}, macro F1 {run['macro_f1']:.2%} (n={run['n']})")

            slug = f"{key}__{set_name.split()[0].lower()}"
            save_confusion_png(
                run["confusion_matrix"],
                labels,
                f"{name} - {set_name}",
                OUTPUT_DIR / f"confusion_{slug}.png",
            )
            with open(OUTPUT_DIR / f"predictions_{slug}.csv", "w", newline="", encoding="utf-8") as f:
                writer = csv.writer(f)
                writer.writerow(["file", "true", "predicted", "confidence"])
                for (p, t), pred, conf in zip(samples, y_pred, confidences):
                    writer.writerow([os.path.relpath(p, REPO_ROOT), labels[t], labels[pred], f"{conf:.6f}"])

    report = {
        "generated_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "labels": labels,
        "runs": runs,
    }
    (OUTPUT_DIR / "metrics.json").write_text(json.dumps(report, indent=2), encoding="utf-8")

    columns = [
        "model_name",
        "test_set",
        "n",
        "accuracy",
        "macro_precision",
        "macro_recall",
        "macro_f1",
        "weighted_f1",
        "latency_ms_median",
        "file_size_mb",
    ]
    with open(OUTPUT_DIR / "summary.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(runs)
    print(f"\nSaved to {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
