"""Evaluate the 7-class MobileNetV2 model on held-out test sets and optional diagnostic images."""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf

from src.bin_classifier import get_bin
from src.data_loader import (
    LABELS_FILE,
    PREPARED_DIR,
    TRASHNET_TEST,
    compute_metrics,
    load_labels,
    load_split_arrays,
    threshold_table,
)
from src.inference import DEFAULT_HISTORY_PATH, DEFAULT_MODEL_PATH, load_confidence_threshold
from src.preprocessing import IMAGE_SUFFIXES, open_image_path, preprocess_image

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_EVAL_DIR = ROOT / "results" / "evaluation"

CONFUSION_PAIRS = [
    ("food", "trash"),
    ("paper", "cardboard"),
    ("plastic", "metal"),
    ("glass", "plastic"),
]

USER_CAMERA_DIAGNOSTIC_LABELS = {
    "WhatsApp Image 2026-12-05 at 11.18.45 AM.jpeg": "metal",
    "WhatsApp Image 2026-12-05 at 11.20.17 AM.jpeg": "plastic",
    "WhatsApp Image 2026-12-05 at 11.21.48 AM.jpeg": "plastic",
    "WhatsApp Image 2026-12-05 at 11.24.14 AM.jpeg": "plastic",
    "WhatsApp Image 2026-12-05 at 11.24.31 AM.jpeg": "paper",
    "WhatsApp Image 2026-12-05 at 11.24.48 AM.jpeg": "plastic",
    "WhatsApp Image 2026-12-05 at 11.25.02 AM.jpeg": "plastic",
    "WhatsApp Image 2026-12-05 at 11.25.41 AM.jpeg": "plastic",
}


def analyze_confusion_pairs(cm: list[list[int]], labels: list[str]) -> dict:
    """Summarize exact bi-directional confusion counts for key material pairs."""
    idx_map = {lbl: i for i, lbl in enumerate(labels)}
    summary: dict[str, dict] = {}
    for a, b in CONFUSION_PAIRS:
        ia, ib = idx_map[a], idx_map[b]
        a_to_b = int(cm[ia][ib])
        b_to_a = int(cm[ib][ia])
        summary[f"{a}_vs_{b}"] = {
            f"{a}_as_{b}": a_to_b,
            f"{b}_as_{a}": b_to_a,
            "total_confusions": a_to_b + b_to_a,
            "same_bin": get_bin(a) == get_bin(b),
        }
    return summary


def save_confusion_matrix_plot(
    cm: np.ndarray,
    labels: list[str],
    out_path: Path,
    title: str = "Seven-Class Test Confusion Matrix",
) -> None:
    """Render and save an annotated 7x7 confusion matrix heatmap."""
    cm_arr = np.asarray(cm, dtype=np.int64)
    row_sums = cm_arr.sum(axis=1, keepdims=True)
    norm = np.divide(cm_arr.astype(np.float32), np.maximum(row_sums, 1), dtype=np.float32)

    fig, ax = plt.subplots(figsize=(9, 7.5))
    im = ax.imshow(norm, interpolation="nearest", cmap="Blues", vmin=0.0, vmax=1.0)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="Row Recall")

    display_labels = [lbl.title() for lbl in labels]
    ax.set(
        xticks=np.arange(len(labels)),
        yticks=np.arange(len(labels)),
        xticklabels=display_labels,
        yticklabels=display_labels,
        ylabel="True Label",
        xlabel="Predicted Label",
        title=title,
    )
    plt.setp(ax.get_xticklabels(), rotation=30, ha="right")

    for i in range(len(labels)):
        for j in range(len(labels)):
            val = cm_arr[i, j]
            pct = norm[i, j] * 100.0
            color = "white" if norm[i, j] >= 0.50 else "#1a1a1a"
            ax.text(j, i, f"{val}\n({pct:.0f}%)", ha="center", va="center", color=color, fontsize=9)

    fig.tight_layout()
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def measure_single_image_latency(model: tf.keras.Model, sample_batch: np.ndarray, max_samples: int = 50) -> dict:
    """Measure average CPU single-image inference time in milliseconds."""
    count = min(max_samples, len(sample_batch))
    if count == 0:
        return {"samples": 0, "mean_ms": 0.0, "p95_ms": 0.0}

    _ = model(sample_batch[:1], training=False)  # warmup trace
    latencies_ms: list[float] = []
    for i in range(count):
        t0 = time.perf_counter()
        _ = model(sample_batch[i : i + 1], training=False)
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)
    arr = np.asarray(latencies_ms, dtype=np.float64)
    return {
        "samples": int(count),
        "mean_ms": round(float(arr.mean()), 2),
        "p95_ms": round(float(np.percentile(arr, 95)), 2),
    }


def evaluate_secondary_trashnet_test(
    model: tf.keras.Model,
    labels: list[str],
    threshold: float,
    trashnet_test_dir: Path = TRASHNET_TEST,
) -> dict | None:
    """Run read-only secondary regression check on untouched 6-class Data/Test/."""
    test_dir = Path(trashnet_test_dir)
    if not test_dir.is_dir():
        return None
    x_tn, y_tn, _ = load_split_arrays(test_dir, labels, preprocess_image)
    probs = model.predict(x_tn, batch_size=32, verbose=0)
    full_metrics = compute_metrics(y_tn, probs, labels, threshold=threshold)
    six_classes = [lbl for lbl in labels if (test_dir / lbl).is_dir()]
    present_f1s = [full_metrics["per_class"][lbl]["f1"] for lbl in six_classes]
    return {
        "note": "Secondary read-only regression check on legacy 6-class TrashNet Data/Test (excludes 'food').",
        "samples": full_metrics["samples"],
        "accuracy": full_metrics["accuracy"],
        "bin_accuracy": full_metrics["bin_accuracy"],
        "six_class_macro_f1": round(float(np.mean(present_f1s)), 4),
        "threshold_coverage": full_metrics["threshold_coverage"],
        "threshold_accepted_accuracy": full_metrics["threshold_accepted_accuracy"],
        "food_false_positives": int(sum(1 for p in np.argmax(probs, axis=1) if labels[int(p)] == "food")),
        "per_class": {lbl: full_metrics["per_class"][lbl] for lbl in six_classes},
    }


def evaluate_diagnostic_camera_photos(
    model: tf.keras.Model,
    labels: list[str],
    threshold: float,
    diagnostic_dir: Path,
) -> dict | None:
    """Evaluate known labeled manual camera photos for diagnostic-only dark/glare comparison."""
    diag_dir = Path(diagnostic_dir)
    if not diag_dir.is_dir():
        return None

    records = []
    for fname, actual in USER_CAMERA_DIAGNOSTIC_LABELS.items():
        path = diag_dir / fname
        if not path.is_file():
            continue
        with open_image_path(path) as img:
            luma = float(np.asarray(img.convert("L"), dtype=np.float32).mean())
            arr = preprocess_image(img)
        probs = np.asarray(model(np.expand_dims(arr, axis=0), training=False), dtype=np.float32)[0]
        pred_idx = int(np.argmax(probs))
        pred = labels[pred_idx]
        conf = float(probs[pred_idx])
        records.append(
            {
                "file": fname,
                "actual": actual,
                "actual_bin": get_bin(actual),
                "predicted": pred,
                "confidence": round(conf, 4),
                "confident": conf >= threshold,
                "predicted_bin": get_bin(pred) if conf >= threshold else "manual_check",
                "class_correct": pred == actual,
                "bin_correct": (get_bin(pred) == get_bin(actual)) if conf >= threshold else None,
                "mean_luma": round(luma, 1),
            }
        )

    if not records:
        return None
    correct = sum(1 for r in records if r["class_correct"])
    confident_recs = [r for r in records if r["confident"]]
    return {
        "note": "Diagnostic-only evaluation on 8 user-supplied manual smartphone photos (excluded from training and val).",
        "total": len(records),
        "raw_class_correct": correct,
        "raw_accuracy": round(correct / len(records), 4),
        "accepted_count": len(confident_recs),
        "accepted_class_correct": sum(1 for r in confident_recs if r["class_correct"]),
        "items": records,
    }


def evaluate_model(
    model_path: Path = DEFAULT_MODEL_PATH,
    prepared_dir: Path = PREPARED_DIR,
    labels_path: Path = LABELS_FILE,
    history_path: Path = DEFAULT_HISTORY_PATH,
    output_dir: Path = DEFAULT_EVAL_DIR,
    trashnet_test_dir: Path = TRASHNET_TEST,
    diagnostic_dir: Path | None = None,
) -> dict:
    """Run complete 7-class evaluation, generate confusion matrix plot, and write JSON report."""
    labels = load_labels(labels_path)
    threshold = load_confidence_threshold(history_path)
    model = tf.keras.models.load_model(model_path)

    test_dir = Path(prepared_dir) / "test"
    x_test, y_test, _ = load_split_arrays(test_dir, labels, preprocess_image)
    probs = model.predict(x_test, batch_size=32, verbose=0)

    metrics = compute_metrics(y_test, probs, labels, threshold=threshold)
    thresh_sweep = threshold_table(y_test, probs)
    pair_analysis = analyze_confusion_pairs(metrics["confusion_matrix"], labels)
    latency = measure_single_image_latency(model, x_test)

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    cm_path = output_dir / "confusion_matrix.png"
    save_confusion_matrix_plot(metrics["confusion_matrix"], labels, cm_path)

    secondary = evaluate_secondary_trashnet_test(model, labels, threshold, trashnet_test_dir)
    diagnostic = (
        evaluate_diagnostic_camera_photos(model, labels, threshold, diagnostic_dir)
        if diagnostic_dir is not None
        else None
    )

    report = {
        "model_path": str(model_path),
        "labels": labels,
        "threshold": threshold,
        "primary_seven_class_test": {
            "split_dir": str(test_dir),
            **metrics,
            "confusion_pair_analysis": pair_analysis,
            "threshold_table": thresh_sweep,
            "latency_cpu": latency,
            "confusion_matrix_plot": str(cm_path),
        },
        "secondary_trashnet_test": secondary,
        "diagnostic_camera_photos": diagnostic,
    }
    report_path = output_dir / "evaluation_metrics.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Saved evaluation report to {report_path} and plot to {cm_path}")
    print(
        f"Primary 7-class Test -> accuracy={metrics['accuracy']:.4f}, "
        f"macro_f1={metrics['macro_f1']:.4f}, bin_accuracy={metrics['bin_accuracy']:.4f}, "
        f"accepted@{threshold:.2f}={metrics['threshold_accepted_accuracy']:.4f} "
        f"(coverage={metrics['threshold_coverage']:.4f})"
    )
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate trained 7-class Smart Waste classifier.")
    parser.add_argument("--model-path", type=Path, default=DEFAULT_MODEL_PATH)
    parser.add_argument("--prepared-dir", type=Path, default=PREPARED_DIR)
    parser.add_argument("--history-path", type=Path, default=DEFAULT_HISTORY_PATH)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_EVAL_DIR)
    parser.add_argument(
        "--diagnostic-dir",
        type=Path,
        default=None,
        help="Optional directory containing the 8 labeled smartphone diagnostic photos.",
    )
    args = parser.parse_args()

    evaluate_model(
        model_path=args.model_path,
        prepared_dir=args.prepared_dir,
        history_path=args.history_path,
        output_dir=args.output_dir,
        diagnostic_dir=args.diagnostic_dir,
    )


if __name__ == "__main__":
    main()
