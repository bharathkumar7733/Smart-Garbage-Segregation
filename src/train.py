"""Train the single 7-class MobileNetV2 waste classifier with validation-only threshold selection."""

from __future__ import annotations

import argparse
import json
import os
import random
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ.setdefault("PYTHONHASHSEED", "42")

import numpy as np
import tensorflow as tf
from sklearn.utils.class_weight import compute_class_weight

from src.data_loader import (
    LABELS_FILE,
    PREPARED_DIR,
    SEED,
    compute_metrics,
    load_labels,
    load_split_arrays,
    select_validation_threshold,
)
from src.preprocessing import IMG_SIZE, preprocess_for_training_uint8

ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = ROOT / "models"
RESULTS_DIR = ROOT / "results"
DEFAULT_MODEL_PATH = MODELS_DIR / "waste_classifier.keras"
DEFAULT_HISTORY_PATH = RESULTS_DIR / "training_history.json"

DEFAULT_BATCH_SIZE = 32
DEFAULT_STAGE1_EPOCHS = 10
DEFAULT_STAGE2_EPOCHS = 15
DEFAULT_FINE_TUNE_LAYERS = 40
DEFAULT_TARGET_ACC = 0.85
DEFAULT_MIN_COVERAGE = 0.50
FALLBACK_THRESHOLD = 0.60


def set_reproducibility(seed: int = SEED) -> None:
    """Fix Python, NumPy, and TensorFlow seeds."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    tf.keras.utils.set_random_seed(seed)


class ArrayBatchSequence(tf.keras.utils.PyDataset):
    """Stream uint8 image arrays as float32 batches with optional sample weights."""

    def __init__(
        self,
        images_uint8: np.ndarray,
        labels: np.ndarray,
        batch_size: int = DEFAULT_BATCH_SIZE,
        shuffle: bool = False,
        sample_weights: np.ndarray | None = None,
        seed: int = SEED,
        **kwargs,
    ) -> None:
        super().__init__(**kwargs)
        self.images_uint8 = images_uint8
        self.labels = labels
        self.batch_size = batch_size
        self.shuffle = shuffle
        self.sample_weights = sample_weights
        self.rng = np.random.default_rng(seed)
        self.indices = np.arange(len(images_uint8))
        if self.shuffle:
            self.rng.shuffle(self.indices)

    def __len__(self) -> int:
        return int(np.ceil(len(self.indices) / self.batch_size))

    def __getitem__(self, idx: int):
        batch_idx = self.indices[idx * self.batch_size : (idx + 1) * self.batch_size]
        x_batch = self.images_uint8[batch_idx].astype(np.float32)
        y_batch = self.labels[batch_idx]
        if self.sample_weights is not None:
            return x_batch, y_batch, self.sample_weights[batch_idx]
        return x_batch, y_batch

    def on_epoch_end(self) -> None:
        if self.shuffle:
            self.rng.shuffle(self.indices)


def get_training_config(
    batch_size: int = DEFAULT_BATCH_SIZE,
    stage1_epochs: int = DEFAULT_STAGE1_EPOCHS,
    stage2_epochs: int = DEFAULT_STAGE2_EPOCHS,
    fine_tune_layers: int = DEFAULT_FINE_TUNE_LAYERS,
    seed: int = SEED,
) -> dict:
    """Return explicit training and augmentation configuration for pre-flight logging."""
    return {
        "architecture": "MobileNetV2",
        "pretrained_weights": "imagenet",
        "input_shape": [IMG_SIZE[0], IMG_SIZE[1], 3],
        "num_classes": 7,
        "preprocessing": "pad_to_square(fill=(128,128,128), LANCZOS) -> float32 [0,255] -> Rescaling(1/127.5, -1)",
        "augmentation": {
            "random_flip": "horizontal",
            "random_rotation": 0.15,
            "random_zoom": 0.15,
            "random_translation": [0.1, 0.1],
            "random_brightness_factor": [-0.35, 0.20],
            "random_contrast_factor": 0.25,
        },
        "batch_size": batch_size,
        "stage1_epochs": stage1_epochs,
        "stage1_lr": 1e-3,
        "stage2_epochs": stage2_epochs,
        "stage2_lr": 1e-4,
        "fine_tune_top_layers": fine_tune_layers,
        "seed": seed,
        "threshold_calibration": {
            "split": "validation_only",
            "target_accepted_accuracy": DEFAULT_TARGET_ACC,
            "min_coverage": DEFAULT_MIN_COVERAGE,
            "fallback_threshold": FALLBACK_THRESHOLD,
        },
    }


def build_model(num_classes: int = 7, weights: str | None = "imagenet", seed: int = SEED) -> tf.keras.Model:
    """Build the single 7-class MobileNetV2 classifier with camera-robust augmentation."""
    inputs = tf.keras.Input(shape=(IMG_SIZE[0], IMG_SIZE[1], 3), name="image_input")
    x = tf.keras.layers.RandomFlip("horizontal", seed=seed)(inputs)
    x = tf.keras.layers.RandomRotation(0.15, seed=seed)(x)
    x = tf.keras.layers.RandomZoom(0.15, seed=seed)(x)
    x = tf.keras.layers.RandomTranslation(0.1, 0.1, seed=seed)(x)
    x = tf.keras.layers.RandomBrightness(factor=(-0.35, 0.20), value_range=(0, 255), seed=seed)(x)
    x = tf.keras.layers.RandomContrast(factor=0.25, value_range=(0, 255), seed=seed)(x)
    x = tf.keras.layers.Rescaling(1.0 / 127.5, offset=-1.0, name="mobilenet_rescale")(x)

    base_model = tf.keras.applications.MobileNetV2(
        input_shape=(IMG_SIZE[0], IMG_SIZE[1], 3),
        include_top=False,
        weights=weights,
        name="mobilenetv2_backbone",
    )
    base_model.trainable = False

    x = base_model(x, training=False)
    x = tf.keras.layers.GlobalAveragePooling2D()(x)
    x = tf.keras.layers.Dropout(0.3, seed=seed)(x)
    x = tf.keras.layers.Dense(128, activation="relu")(x)
    x = tf.keras.layers.Dropout(0.2, seed=seed)(x)
    outputs = tf.keras.layers.Dense(num_classes, activation="softmax", name="class_probabilities")(x)

    return tf.keras.Model(inputs=inputs, outputs=outputs, name="smart_waste_mobilenetv2_7class")


def train_model(
    prepared_dir: Path = PREPARED_DIR,
    labels_path: Path = LABELS_FILE,
    model_path: Path = DEFAULT_MODEL_PATH,
    history_path: Path = DEFAULT_HISTORY_PATH,
    batch_size: int = DEFAULT_BATCH_SIZE,
    stage1_epochs: int = DEFAULT_STAGE1_EPOCHS,
    stage2_epochs: int = DEFAULT_STAGE2_EPOCHS,
    fine_tune_layers: int = DEFAULT_FINE_TUNE_LAYERS,
    weights: str | None = "imagenet",
    seed: int = SEED,
) -> dict:
    """Train MobileNetV2 in two stages and calibrate confidence threshold on validation only."""
    set_reproducibility(seed)
    labels = load_labels(labels_path)
    config = get_training_config(batch_size, stage1_epochs, stage2_epochs, fine_tune_layers, seed)

    train_dir = Path(prepared_dir) / "train"
    val_dir = Path(prepared_dir) / "validation"
    print(f"Loading training images from {train_dir} ...")
    x_train, y_train, _ = load_split_arrays(train_dir, labels, preprocess_for_training_uint8)
    print(f"Loading validation images from {val_dir} ...")
    x_val, y_val, _ = load_split_arrays(val_dir, labels, preprocess_for_training_uint8)

    classes = np.arange(len(labels))
    raw_weights = compute_class_weight("balanced", classes=classes, y=y_train)
    class_weight_dict = {labels[i]: round(float(raw_weights[i]), 4) for i in range(len(labels))}
    sample_weights = raw_weights[y_train].astype(np.float32)

    train_seq = ArrayBatchSequence(x_train, y_train, batch_size=batch_size, shuffle=True, sample_weights=sample_weights, seed=seed)
    val_seq = ArrayBatchSequence(x_val, y_val, batch_size=batch_size, shuffle=False, seed=seed)

    model_path = Path(model_path)
    model_path.parent.mkdir(parents=True, exist_ok=True)
    stage1_ckpt = model_path.with_name(f"{model_path.stem}_stage1_tmp.keras")
    stage2_ckpt = model_path.with_name(f"{model_path.stem}_stage2_tmp.keras")

    model = build_model(num_classes=len(labels), weights=weights, seed=seed)

    # Stage 1: train custom classification head with frozen ImageNet backbone.
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    s1_callbacks = [
        tf.keras.callbacks.EarlyStopping(monitor="val_accuracy", mode="max", patience=4, restore_best_weights=True),
        tf.keras.callbacks.ModelCheckpoint(stage1_ckpt, monitor="val_accuracy", mode="max", save_best_only=True),
    ]
    print("\n--- Stage 1: Training classification head ---")
    h1 = model.fit(train_seq, validation_data=val_seq, epochs=stage1_epochs, callbacks=s1_callbacks, verbose=2)

    if stage1_ckpt.is_file():
        model = tf.keras.models.load_model(stage1_ckpt)
    s1_best_val_acc = float(max(h1.history.get("val_accuracy", [0.0])))

    # Stage 2: unfreeze top layers of MobileNetV2 while keeping BatchNormalization layers frozen.
    if stage2_epochs > 0:
        base_model = model.get_layer("mobilenetv2_backbone")
        base_model.trainable = True
        cutoff = max(0, len(base_model.layers) - fine_tune_layers)
        for layer in base_model.layers[:cutoff]:
            layer.trainable = False
        for layer in base_model.layers[cutoff:]:
            if isinstance(layer, tf.keras.layers.BatchNormalization):
                layer.trainable = False

        model.compile(
            optimizer=tf.keras.optimizers.Adam(learning_rate=1e-4),
            loss="sparse_categorical_crossentropy",
            metrics=["accuracy"],
        )
        s2_callbacks = [
            tf.keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=2, min_lr=1e-6),
            tf.keras.callbacks.EarlyStopping(monitor="val_accuracy", mode="max", patience=5, restore_best_weights=True),
            tf.keras.callbacks.ModelCheckpoint(stage2_ckpt, monitor="val_accuracy", mode="max", save_best_only=True),
        ]
        print(f"\n--- Stage 2: Fine-tuning top {fine_tune_layers} MobileNetV2 layers ---")
        h2 = model.fit(train_seq, validation_data=val_seq, epochs=stage2_epochs, callbacks=s2_callbacks, verbose=2)
        s2_best_val_acc = float(max(h2.history.get("val_accuracy", [0.0])))
        stage2_hist = {k: [float(v) for v in vals] for k, vals in h2.history.items()}

        if stage2_ckpt.is_file() and s2_best_val_acc >= s1_best_val_acc:
            best_model = tf.keras.models.load_model(stage2_ckpt)
        elif stage1_ckpt.is_file():
            best_model = tf.keras.models.load_model(stage1_ckpt)
        else:
            best_model = model
    else:
        stage2_hist = {}
        best_model = model

    best_model.save(model_path)
    for tmp in (stage1_ckpt, stage2_ckpt):
        if tmp.is_file():
            tmp.unlink()

    # Calibrate confidence threshold using validation set ONLY.
    val_eval_seq = ArrayBatchSequence(x_val, y_val, batch_size=batch_size, shuffle=False, seed=seed)
    val_probs = best_model.predict(val_eval_seq, verbose=0)
    selected_threshold, val_thresh_table = select_validation_threshold(
        y_val,
        val_probs,
        target_accuracy=DEFAULT_TARGET_ACC,
        min_coverage=DEFAULT_MIN_COVERAGE,
        fallback=FALLBACK_THRESHOLD,
    )
    val_metrics = compute_metrics(y_val, val_probs, labels, threshold=selected_threshold)

    summary = {
        "model_path": str(model_path),
        "labels": labels,
        "config": config,
        "class_weights": class_weight_dict,
        "train_samples": int(len(y_train)),
        "validation_samples": int(len(y_val)),
        "stage1_history": {k: [float(v) for v in vals] for k, vals in h1.history.items()},
        "stage2_history": stage2_hist,
        "selected_threshold": selected_threshold,
        "validation_threshold_table": val_thresh_table,
        "validation_metrics": val_metrics,
    }
    history_path = Path(history_path)
    history_path.parent.mkdir(parents=True, exist_ok=True)
    history_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nSaved model to {model_path}")
    print(f"Validation accuracy={val_metrics['accuracy']:.4f}, selected_threshold={selected_threshold:.2f}")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Train 7-class MobileNetV2 Smart Waste Segregation model.")
    parser.add_argument("--prepared-dir", type=Path, default=PREPARED_DIR)
    parser.add_argument("--model-path", type=Path, default=DEFAULT_MODEL_PATH)
    parser.add_argument("--history-path", type=Path, default=DEFAULT_HISTORY_PATH)
    parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
    parser.add_argument("--stage1-epochs", type=int, default=DEFAULT_STAGE1_EPOCHS)
    parser.add_argument("--stage2-epochs", type=int, default=DEFAULT_STAGE2_EPOCHS)
    parser.add_argument("--fine-tune-layers", type=int, default=DEFAULT_FINE_TUNE_LAYERS)
    parser.add_argument("--no-imagenet", action="store_true", help="Random initialization (for isolated smoke tests)")
    args = parser.parse_args()

    train_model(
        prepared_dir=args.prepared_dir,
        model_path=args.model_path,
        history_path=args.history_path,
        batch_size=args.batch_size,
        stage1_epochs=args.stage1_epochs,
        stage2_epochs=args.stage2_epochs,
        fine_tune_layers=args.fine_tune_layers,
        weights=None if args.no_imagenet else "imagenet",
    )


if __name__ == "__main__":
    main()
