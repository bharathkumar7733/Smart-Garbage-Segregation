"""
MobileNetV2 Transfer Learning Training Pipeline
Smart Waste Segregation Project

Features:
- ImageNet pre-trained MobileNetV2 backbone.
- Stratified 80/20 train/validation split strictly from Data/Train.
- Data augmentation and balanced class weighting for minority classes (e.g. trash).
- Two-stage training: Head training (frozen backbone) followed by controlled fine-tuning.
- Checkpointing best model to models/mobilenetv2_best.keras.
- Saving training history to results/training_history_mobilenetv2.json.
- Completely excludes Data/Test from training and model selection.
"""

import os
import sys
import json
import random
from pathlib import Path
import numpy as np

# Set environment
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '1'

import tensorflow as tf
from tensorflow.keras import layers, Model
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint, ReduceLROnPlateau
from sklearn.utils.class_weight import compute_class_weight

# Set reproducible seeds
SEED = 42
random.seed(SEED)
np.random.seed(SEED)
tf.random.set_seed(SEED)

REPO_ROOT = Path(__file__).resolve().parent.parent
DATA_TRAIN_DIR = REPO_ROOT / "Data" / "Train"
LABELS_PATH = REPO_ROOT / "Labels.txt"
MODELS_DIR = REPO_ROOT / "models"
RESULTS_DIR = REPO_ROOT / "results"

MODELS_DIR.mkdir(parents=True, exist_ok=True)
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

IMG_SIZE = (224, 224)
BATCH_SIZE = 32

def load_verified_labels():
    if not LABELS_PATH.exists():
        raise FileNotFoundError(f"Labels.txt missing at {LABELS_PATH}")
    with open(LABELS_PATH, "r", encoding="utf-8") as f:
        labels = [line.strip() for line in f if line.strip()]
    return labels

def create_datasets(labels):
    print("Loading training and validation datasets from Data/Train...")
    # Load training split (80%)
    train_ds = tf.keras.utils.image_dataset_from_directory(
        directory=str(DATA_TRAIN_DIR),
        labels="inferred",
        label_mode="int",
        class_names=labels,
        color_mode="rgb",
        batch_size=BATCH_SIZE,
        image_size=IMG_SIZE,
        shuffle=True,
        seed=SEED,
        validation_split=0.2,
        subset="training"
    )

    # Load validation split (20%)
    val_ds = tf.keras.utils.image_dataset_from_directory(
        directory=str(DATA_TRAIN_DIR),
        labels="inferred",
        label_mode="int",
        class_names=labels,
        color_mode="rgb",
        batch_size=BATCH_SIZE,
        image_size=IMG_SIZE,
        shuffle=False,
        seed=SEED,
        validation_split=0.2,
        subset="validation"
    )

    # Verify class names
    if train_ds.class_names != labels:
        raise ValueError(f"Dataset classes {train_ds.class_names} do not match verified labels {labels}")

    return train_ds, val_ds

def calculate_class_weights(labels):
    # Calculate balanced class weights based on Data/Train distribution
    counts = {}
    for name in labels:
        class_dir = DATA_TRAIN_DIR / name
        c = len(list(class_dir.glob("*.jpg")) + list(class_dir.glob("*.png")) + list(class_dir.glob("*.jpeg")))
        counts[name] = c

    total_samples = sum(counts.values())
    n_classes = len(labels)
    class_weights = {}
    print(f"Train set distribution ({total_samples} total):")
    for idx, name in enumerate(labels):
        w = total_samples / (n_classes * counts[name])
        class_weights[idx] = round(float(w), 4)
        print(f"  [{idx}] {name:10s}: {counts[name]:4d} images -> weight: {class_weights[idx]:.4f}")

    return class_weights

def build_mobilenetv2_model(num_classes=6):
    inputs = layers.Input(shape=(224, 224, 3), name="input_image")

    # Data augmentation block
    x = layers.RandomFlip("horizontal", seed=SEED)(inputs)
    x = layers.RandomRotation(0.15, seed=SEED)(x)
    x = layers.RandomZoom(0.15, seed=SEED)(x)
    x = layers.RandomTranslation(0.1, 0.1, seed=SEED)(x)

    # Preprocessing to [-1, 1] matching MobileNetV2 ImageNet training
    x = layers.Rescaling(scale=1.0 / 127.5, offset=-1.0, name="mobilenetv2_rescaling")(x)

    # MobileNetV2 Base
    base_model = MobileNetV2(
        input_shape=(224, 224, 3),
        include_top=False,
        weights="imagenet"
    )
    base_model.trainable = False

    x = base_model(x, training=False)
    x = layers.GlobalAveragePooling2D(name="global_avg_pool")(x)
    x = layers.Dropout(0.3, seed=SEED, name="dropout_1")(x)
    x = layers.Dense(128, activation="relu", name="dense_features")(x)
    x = layers.Dropout(0.2, seed=SEED, name="dropout_2")(x)
    outputs = layers.Dense(num_classes, activation="softmax", name="predictions")(x)

    model = Model(inputs=inputs, outputs=outputs, name="MobileNetV2_WasteClassifier")
    return model, base_model

def train():
    labels = load_verified_labels()
    print(f"Verified Labels ({len(labels)}): {labels}")

    train_ds, val_ds = create_datasets(labels)
    class_weights = calculate_class_weights(labels)

    # Performance optimization: prefetch
    autotune = tf.data.AUTOTUNE
    train_ds = train_ds.prefetch(buffer_size=autotune)
    val_ds = val_ds.prefetch(buffer_size=autotune)

    # Build model
    model, base_model = build_mobilenetv2_model(num_classes=len(labels))
    best_model_path = MODELS_DIR / "mobilenetv2_best.keras"

    # ==========================================
    # STAGE 1: Train Classification Head
    # ==========================================
    print("\n--- STAGE 1: Training Classification Head (Backbone Frozen) ---")
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"]
    )
    model.summary()

    callbacks_stage1 = [
        EarlyStopping(monitor="val_loss", patience=4, restore_best_weights=True, verbose=1),
        ModelCheckpoint(str(best_model_path), monitor="val_loss", save_best_only=True, verbose=1),
        ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=2, min_lr=1e-5, verbose=1)
    ]

    history_stage1 = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=12,
        class_weight=class_weights,
        callbacks=callbacks_stage1
    )

    # ==========================================
    # STAGE 2: Controlled Fine-Tuning
    # ==========================================
    print("\n--- STAGE 2: Controlled Fine-Tuning of Top Backbone Layers ---")
    base_model.trainable = True
    # Freeze all layers except the top 30 layers
    fine_tune_at = len(base_model.layers) - 30
    for layer in base_model.layers[:fine_tune_at]:
        layer.trainable = False
    # Freeze batch normalization statistics for stability
    for layer in base_model.layers:
        if isinstance(layer, layers.BatchNormalization):
            layer.trainable = False

    trainable_count = sum(np.prod(p.shape) for p in model.trainable_weights)
    print(f"Total layers in base model: {len(base_model.layers)}")
    print(f"Fine-tuning layers from index {fine_tune_at} to {len(base_model.layers)}")
    print(f"Trainable parameters in Stage 2: {trainable_count:,}")

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-5),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"]
    )

    callbacks_stage2 = [
        EarlyStopping(monitor="val_loss", patience=4, restore_best_weights=True, verbose=1),
        ModelCheckpoint(str(best_model_path), monitor="val_loss", save_best_only=True, verbose=1),
        ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=2, min_lr=1e-7, verbose=1)
    ]

    history_stage2 = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=8,
        class_weight=class_weights,
        callbacks=callbacks_stage2
    )

    # Combine and save history
    full_history = {
        "stage1": {k: [float(val) for val in v] for k, v in history_stage1.history.items()},
        "stage2": {k: [float(val) for val in v] for k, v in history_stage2.history.items()},
        "config": {
            "image_size": list(IMG_SIZE),
            "batch_size": BATCH_SIZE,
            "seed": SEED,
            "class_weights": class_weights,
            "labels": labels,
            "frozen_layers": fine_tune_at,
            "total_backbone_layers": len(base_model.layers)
        }
    }

    history_path = RESULTS_DIR / "training_history_mobilenetv2.json"
    with open(history_path, "w", encoding="utf-8") as f:
        json.dump(full_history, f, indent=2)

    print(f"\n[DONE] MobileNetV2 model training complete.")
    print(f" - Best model saved to: {best_model_path}")
    print(f" - Training history saved to: {history_path}")

if __name__ == "__main__":
    train()
