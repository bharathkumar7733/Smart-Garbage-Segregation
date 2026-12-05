"""Inference pipeline for the 7-class Smart Waste Segregation MobileNetV2 classifier."""

from __future__ import annotations

import functools
import json
import os
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import numpy as np
import tensorflow as tf
from PIL import Image

from src.bin_classifier import recommend_disposal
from src.data_loader import LABELS_FILE, load_labels
from src.preprocessing import open_image_bytes, open_image_path, preprocess_image

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_MODEL_PATH = ROOT / "models" / "waste_classifier.keras"
DEFAULT_HISTORY_PATH = ROOT / "results" / "training_history.json"
FALLBACK_THRESHOLD = 0.60


def load_confidence_threshold(
    history_path: Path = DEFAULT_HISTORY_PATH,
    fallback: float = FALLBACK_THRESHOLD,
) -> float:
    """Load validation-calibrated confidence threshold from training_history.json."""
    path = Path(history_path)
    if not path.is_file():
        return float(fallback)
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        val = float(data["selected_threshold"])
        if 0.0 < val < 1.0:
            return val
    except (KeyError, TypeError, ValueError, json.JSONDecodeError):
        pass
    return float(fallback)


class WasteClassifier:
    """Loads one 7-class model and produces bin-mapped disposal predictions."""

    def __init__(
        self,
        model_path: Path = DEFAULT_MODEL_PATH,
        labels_path: Path = LABELS_FILE,
        history_path: Path = DEFAULT_HISTORY_PATH,
        threshold: float | None = None,
        model=None,
    ) -> None:
        self.model_path = Path(model_path)
        self.labels_path = Path(labels_path)
        self.history_path = Path(history_path)
        self.labels = load_labels(self.labels_path)
        self.threshold = (
            float(threshold)
            if threshold is not None
            else load_confidence_threshold(self.history_path, fallback=FALLBACK_THRESHOLD)
        )
        if model is not None:
            self.model = model
        else:
            if not self.model_path.is_file():
                raise FileNotFoundError(
                    f"Trained model not found at {self.model_path}. Run 'python -m src.train' first."
                )
            self.model = tf.keras.models.load_model(self.model_path)

    def predict_probs(self, image: Image.Image) -> np.ndarray:
        """Run unified square-padded preprocessing and return 7-class probability vector."""
        arr = preprocess_image(image)
        batch = np.expand_dims(arr, axis=0)
        raw = self.model(batch, training=False)
        probs = np.asarray(raw, dtype=np.float32)[0]
        if probs.shape != (len(self.labels),):
            raise ValueError(f"Expected {len(self.labels)} output classes, got {probs.shape}")
        total = float(probs.sum())
        if total > 0.0 and abs(total - 1.0) > 1e-4:
            probs = probs / total
        return probs

    def predict(self, image: Image.Image) -> dict:
        """Predict waste class, confidence score, bin recommendation, and guidance."""
        probs = self.predict_probs(image)
        top_idx = int(np.argmax(probs))
        category = self.labels[top_idx]
        confidence = float(probs[top_idx])
        disposal = recommend_disposal(category=category, confidence=confidence, threshold=self.threshold)
        return {
            **disposal,
            "probabilities": {self.labels[i]: float(probs[i]) for i in range(len(self.labels))},
        }

    def predict_bytes(self, data: bytes) -> dict:
        """Decode raw uploaded/captured image bytes safely and predict."""
        with open_image_bytes(data) as img:
            return self.predict(img)

    def predict_path(self, path: str | Path) -> dict:
        """Open an image file cleanly and predict."""
        with open_image_path(path) as img:
            return self.predict(img)


@functools.lru_cache(maxsize=2)
def _cached_classifier(model_path_str: str, labels_path_str: str, history_path_str: str, mtime_ns: int) -> WasteClassifier:
    del mtime_ns
    return WasteClassifier(
        model_path=Path(model_path_str),
        labels_path=Path(labels_path_str),
        history_path=Path(history_path_str),
    )


def get_classifier(
    model_path: Path = DEFAULT_MODEL_PATH,
    labels_path: Path = LABELS_FILE,
    history_path: Path = DEFAULT_HISTORY_PATH,
) -> WasteClassifier:
    """Return a cached WasteClassifier instance keyed by model modification time."""
    resolved_model = Path(model_path).resolve()
    mtime_ns = resolved_model.stat().st_mtime_ns if resolved_model.is_file() else 0
    return _cached_classifier(
        str(resolved_model),
        str(Path(labels_path).resolve()),
        str(Path(history_path).resolve()),
        mtime_ns,
    )


def clear_classifier_cache() -> None:
    """Clear the cached WasteClassifier instance (useful after retraining or in tests)."""
    _cached_classifier.cache_clear()
