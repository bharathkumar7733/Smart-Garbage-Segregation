"""
Train MobileNetV2 transfer learning with stratified, disjoint splits.

Usage (from the repository root):
    python src/train_mobilenet.py --data trashnet
    python src/train_mobilenet.py --data combined

Key properties:
- Deterministic stratified 80/20 TrashNet split (cross-class exact duplicates excluded).
- Consistent EXIF orientation transpose and Pillow LANCZOS resizing matching inference.
- Class weights computed strictly from the training split.
- Two stages: classifier head, then fine-tuning of the top 30 backbone layers.
- Validation-only confidence threshold selection saved into training history JSON.
- Test folders and existing models/mobilenetv2_best.keras are never modified.
"""

import argparse
import hashlib
import json
import os
import random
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
from PIL import Image

from common import (
    MODELS_DIR,
    RESULTS_DIR,
    SEED,
    build_splits_with_report,
    compute_metrics,
    load_labels,
    select_validation_threshold,
    threshold_table,
)
from inference import IMG_SIZE, open_image_path

BATCH_SIZE = 32
OUTPUT_NAMES = {"trashnet": "mobilenetv2_trashnet_v2", "combined": "mobilenetv2_combined"}


def _load_resized_uint8(path_bytes):
    path_str = path_bytes.decode("utf-8") if isinstance(path_bytes, (bytes, bytearray)) else str(path_bytes)
    image = open_image_path(path_str)
    resample = getattr(Image, "Resampling", Image).LANCZOS
    resized = image.resize(IMG_SIZE, resample=resample)
    return np.array(resized, dtype=np.uint8)


def make_dataset(tf, samples, training):
    paths = [p for p, _ in samples]
    targets = np.array([y for _, y in samples], dtype=np.int32)

    def load_u8(path, label):
        image = tf.numpy_function(_load_resized_uint8, [path], tf.uint8)
        image.set_shape((*IMG_SIZE, 3))
        return image, label

    def to_float(image, label):
        return tf.cast(image, tf.float32), label

    ds = tf.data.Dataset.from_tensor_slices((paths, targets))
    ds = ds.map(load_u8, num_parallel_calls=tf.data.AUTOTUNE).cache()
    if training:
        ds = ds.shuffle(len(paths), seed=SEED, reshuffle_each_iteration=True)
    ds = ds.map(to_float, num_parallel_calls=tf.data.AUTOTUNE)
    return ds.batch(BATCH_SIZE).prefetch(tf.data.AUTOTUNE)


def build_model(tf, num_classes):
    layers = tf.keras.layers
    inputs = layers.Input(shape=(*IMG_SIZE, 3), name="input_image")
    x = layers.RandomFlip("horizontal", seed=SEED)(inputs)
    x = layers.RandomRotation(0.15, seed=SEED)(x)
    x = layers.RandomZoom(0.15, seed=SEED)(x)
    x = layers.RandomTranslation(0.1, 0.1, seed=SEED)(x)
    x = layers.Rescaling(scale=1.0 / 127.5, offset=-1.0, name="mobilenetv2_rescaling")(x)

    base = tf.keras.applications.MobileNetV2(
        input_shape=(*IMG_SIZE, 3), include_top=False, weights="imagenet"
    )
    base.trainable = False

    x = base(x, training=False)
    x = layers.GlobalAveragePooling2D(name="global_avg_pool")(x)
    x = layers.Dropout(0.3, seed=SEED, name="dropout_1")(x)
    x = layers.Dense(128, activation="relu", name="dense_features")(x)
    x = layers.Dropout(0.2, seed=SEED, name="dropout_2")(x)
    outputs = layers.Dense(num_classes, activation="softmax", name="predictions")(x)
    return tf.keras.Model(inputs, outputs, name="MobileNetV2_WasteClassifier"), base


def train(data, head_epochs, finetune_epochs, overwrite):
    import tensorflow as tf
    from sklearn.utils.class_weight import compute_class_weight

    random.seed(SEED)
    np.random.seed(SEED)
    tf.random.set_seed(SEED)

    labels = load_labels()
    MODELS_DIR.mkdir(exist_ok=True)
    RESULTS_DIR.mkdir(exist_ok=True)
    model_path = MODELS_DIR / f"{OUTPUT_NAMES[data]}.keras"
    if model_path.exists() and not overwrite:
        raise SystemExit(f"{model_path} already exists. Use --overwrite to replace it.")
    if model_path.exists():
        model_path.unlink()

    train_samples, val_samples, split_report = build_splits_with_report(data, labels)
    y_train = np.array([y for _, y in train_samples])
    weights = compute_class_weight("balanced", classes=np.arange(len(labels)), y=y_train)
    class_weights = {i: float(w) for i, w in enumerate(weights)}

    print(f"Data: {data} | train {len(train_samples)} | validation {len(val_samples)}")
    if split_report.get("curated_exclusions"):
        excluded_names = [Path(e["relative_path"]).name for e in split_report["curated_exclusions"]]
        print(f"Excluded {len(excluded_names)} curated mislabeled duplicate copies: {excluded_names}")
    if split_report.get("excluded_cross_class_conflicts"):
        print(f"Excluded {len(split_report['excluded_cross_class_conflicts'])} unresolved cross-class duplicate conflict groups.")
    for i, name in enumerate(labels):
        n_val = sum(y == i for _, y in val_samples)
        print(f"  {name:<10} train {int((y_train == i).sum()):>5}  val {n_val:>4}  weight {class_weights[i]:.3f}")

    train_ds = make_dataset(tf, train_samples, training=True)
    val_ds = make_dataset(tf, val_samples, training=False)
    model, base = build_model(tf, len(labels))

    def callbacks(min_lr, best=None):
        cb = tf.keras.callbacks
        return [
            cb.EarlyStopping(monitor="val_loss", patience=4, restore_best_weights=True, verbose=1),
            cb.ModelCheckpoint(
                str(model_path),
                monitor="val_loss",
                save_best_only=True,
                initial_value_threshold=best,
                verbose=1,
            ),
            cb.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=2, min_lr=min_lr, verbose=1),
        ]

    def compile_model(lr):
        model.compile(
            optimizer=tf.keras.optimizers.Adam(learning_rate=lr),
            loss="sparse_categorical_crossentropy",
            metrics=["accuracy"],
        )

    started_at = datetime.now().astimezone().isoformat(timespec="seconds")
    t_start = time.perf_counter()

    print("\n--- Stage 1: classifier head ---")
    t_s1 = time.perf_counter()
    compile_model(1e-3)
    h1 = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=head_epochs,
        class_weight=class_weights,
        callbacks=callbacks(1e-5),
    )
    stage1_duration = time.perf_counter() - t_s1

    print("\n--- Stage 2: fine-tuning ---")
    t_s2 = time.perf_counter()
    base.trainable = True
    fine_tune_at = len(base.layers) - 30
    for i, layer in enumerate(base.layers):
        if i < fine_tune_at or isinstance(layer, tf.keras.layers.BatchNormalization):
            layer.trainable = False
    compile_model(1e-5)
    h2 = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=finetune_epochs,
        class_weight=class_weights,
        callbacks=callbacks(1e-7, best=min(h1.history["val_loss"])),
    )
    stage2_duration = time.perf_counter() - t_s2
    total_duration = time.perf_counter() - t_start
    completed_at = datetime.now().astimezone().isoformat(timespec="seconds")

    best_model = tf.keras.models.load_model(str(model_path))
    probs = best_model.predict(val_ds, verbose=0)
    y_val = np.array([y for _, y in val_samples])
    y_val_pred = probs.argmax(axis=1).tolist()
    confidences = probs.max(axis=1).tolist()
    correct = (probs.argmax(axis=1) == y_val).tolist()

    val_table = threshold_table(confidences, correct)
    selected_threshold = select_validation_threshold(confidences, correct)
    val_metrics = compute_metrics(y_val.tolist(), y_val_pred, labels)
    ckpt_sha256 = hashlib.sha256(model_path.read_bytes()).hexdigest()
    ckpt_size_mb = round(model_path.stat().st_size / (1024 * 1024), 2)

    history = {
        "started_at": started_at,
        "completed_at": completed_at,
        "duration_seconds": {
            "stage1": round(stage1_duration, 2),
            "stage2": round(stage2_duration, 2),
            "total": round(total_duration, 2),
        },
        "checkpoint": {
            "path": str(model_path.relative_to(REPO_ROOT)),
            "sha256": ckpt_sha256,
            "size_mb": ckpt_size_mb,
            "total_parameters": int(best_model.count_params()),
        },
        "stage1": {k: [float(v) for v in vals] for k, vals in h1.history.items()},
        "stage2": {k: [float(v) for v in vals] for k, vals in h2.history.items()},
        "validation": {
            "accuracy": float(np.mean(correct)),
            "metrics": val_metrics,
            "thresholds": val_table,
            "selected_threshold": selected_threshold,
        },
        "split_report": split_report,
        "config": {
            "data": data,
            "seed": SEED,
            "optimizer": "Adam",
            "stage1_learning_rate": 1e-3,
            "stage2_learning_rate": 1e-5,
            "stage1_max_epochs": head_epochs,
            "stage1_epochs_run": len(h1.history.get("loss", [])),
            "stage2_max_epochs": finetune_epochs,
            "stage2_epochs_run": len(h2.history.get("loss", [])),
            "fine_tune_at_layer": fine_tune_at,
            "total_backbone_layers": len(base.layers),
            "batchnorm_frozen_in_stage2": True,
            "image_size": list(IMG_SIZE),
            "batch_size": BATCH_SIZE,
            "labels": labels,
            "train_images": len(train_samples),
            "validation_images": len(val_samples),
            "class_weights": class_weights,
        },
    }
    history_path = RESULTS_DIR / f"training_history_{OUTPUT_NAMES[data]}.json"
    history_path.write_text(json.dumps(history, indent=2), encoding="utf-8")

    print(f"\nTraining complete in {total_duration:.1f}s (Stage 1: {stage1_duration:.1f}s, Stage 2: {stage2_duration:.1f}s)")
    print(f"Validation accuracy of saved model: {history['validation']['accuracy']:.2%} (macro F1: {val_metrics['macro_f1']:.2%})")
    print(
        f"Selected validation threshold: {selected_threshold['threshold']:.2f} "
        f"({selected_threshold['selection_rule']})"
    )
    for row in val_table:
        acc = row["accepted_accuracy"]
        print(
            f"  threshold {row['threshold']:.2f}: accepts {row['coverage']:.1%}, "
            f"accuracy on accepted {'-' if acc is None else format(acc, '.1%')}"
        )
    print(f"Model:   {model_path} ({ckpt_size_mb} MB, sha256={ckpt_sha256[:12]}...)\nHistory: {history_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", choices=sorted(OUTPUT_NAMES), required=True)
    parser.add_argument("--head-epochs", type=int, default=12)
    parser.add_argument("--finetune-epochs", type=int, default=8)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    train(args.data, args.head_epochs, args.finetune_epochs, args.overwrite)
