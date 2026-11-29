import os
import sys
from pathlib import Path
import numpy as np
from PIL import Image

# Enable OneDNN optimizations
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '1'

import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout

REPO_ROOT = Path(__file__).resolve().parent.parent
LABELS_PATH = REPO_ROOT / "Labels.txt"
TRAIN_DATA_PATH = REPO_ROOT / "Data" / "Train"
DEFAULT_WEIGHTS_PATH = REPO_ROOT / "weights" / "modelnew.h5"

def gen_labels():
    """
    Returns class label mapping {0: 'cardboard', 1: 'glass', ...}.
    Loads from Labels.txt first to avoid scanning the filesystem on every request.
    Falls back to Data/Train directory structure if Labels.txt is unavailable.
    """
    if LABELS_PATH.exists():
        with open(LABELS_PATH, "r", encoding="utf-8") as f:
            classes = [line.strip() for line in f if line.strip()]
        return {i: name for i, name in enumerate(classes)}

    if TRAIN_DATA_PATH.exists():
        from tensorflow.keras.preprocessing.image import ImageDataGenerator
        train_gen = ImageDataGenerator(rescale=1/255)
        flow = train_gen.flow_from_directory(
            str(TRAIN_DATA_PATH),
            target_size=(300, 300),
            batch_size=32,
            class_mode='sparse'
        )
        return {v: k for k, v in flow.class_indices.items()}

    # Default fallback matching the canonical 6 categories
    return {0: "cardboard", 1: "glass", 2: "metal", 3: "paper", 4: "plastic", 5: "trash"}

def preprocess(image: Image.Image) -> np.ndarray:
    """
    Preprocesses PIL image to normalized (300, 300, 3) float32 numpy array.
    Compatible with Pillow >= 10.0 (uses LANCZOS resampling).
    Ensures RGB channels (converts RGBA/grayscale).
    """
    if image.mode != "RGB":
        image = image.convert("RGB")
    
    resample_filter = getattr(Image, "Resampling", Image).LANCZOS
    resized = image.resize((300, 300), resample=resample_filter)
    arr = np.array(resized, dtype=np.float32) / 255.0
    return arr

def model_arc() -> Sequential:
    """
    Builds the original baseline Sequential CNN architecture.
    """
    model = Sequential([
        # Convolution blocks
        Conv2D(32, kernel_size=(3, 3), padding='same', input_shape=(300, 300, 3), activation='relu'),
        MaxPooling2D(pool_size=2),

        Conv2D(64, kernel_size=(3, 3), padding='same', activation='relu'),
        MaxPooling2D(pool_size=2),

        Conv2D(32, kernel_size=(3, 3), padding='same', activation='relu'),
        MaxPooling2D(pool_size=2),

        # Classification layers
        Flatten(),
        Dense(64, activation='relu'),
        Dropout(0.2),
        Dense(32, activation='relu'),
        Dropout(0.2),
        Dense(6, activation='softmax')
    ])

    model.compile(optimizer='adam', loss='sparse_categorical_crossentropy', metrics=['accuracy'])
    return model

def load_baseline_model(weights_path=None) -> Sequential:
    """
    Instantiates baseline CNN and loads pre-trained weights.
    """
    target_weights = Path(weights_path) if weights_path else DEFAULT_WEIGHTS_PATH
    if not target_weights.exists():
        raise FileNotFoundError(f"Weights file not found at: {target_weights}")
    
    model = model_arc()
    model.load_weights(str(target_weights))
    return model

