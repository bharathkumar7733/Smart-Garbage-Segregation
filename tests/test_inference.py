"""Tests for model loading, threshold calibration loading, and 7-class inference."""

from __future__ import annotations

import io
import json
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from src.bin_classifier import LOW_CONFIDENCE_MESSAGE
from src.data_loader import PREPARED_DIR, load_labels
from src.inference import (
    DEFAULT_HISTORY_PATH,
    DEFAULT_MODEL_PATH,
    FALLBACK_THRESHOLD,
    WasteClassifier,
    load_confidence_threshold,
)


class _StubModel:
    def __init__(self, probs: np.ndarray) -> None:
        self._probs = np.asarray(probs, dtype=np.float32)

    def __call__(self, x, training=False):
        del training
        assert x.shape == (1, 224, 224, 3)
        return np.expand_dims(self._probs, axis=0)


def test_load_confidence_threshold_reads_history_and_falls_back(tmp_path):
    missing = tmp_path / "missing.json"
    assert load_confidence_threshold(missing) == FALLBACK_THRESHOLD

    valid = tmp_path / "history.json"
    valid.write_text(json.dumps({"selected_threshold": 0.65}), encoding="utf-8")
    assert load_confidence_threshold(valid) == 0.65

    bad = tmp_path / "bad.json"
    bad.write_text("{not-json", encoding="utf-8")
    assert load_confidence_threshold(bad) == FALLBACK_THRESHOLD


def test_classifier_predicts_food_and_degradable_bin(tmp_path):
    # Index 1 = "food" in sorted Labels.txt
    probs = np.array([0.01, 0.94, 0.01, 0.01, 0.01, 0.01, 0.01], dtype=np.float32)
    clf = WasteClassifier(threshold=0.60, model=_StubModel(probs))

    buf = io.BytesIO()
    Image.new("RGB", (300, 500), (220, 200, 40)).save(buf, format="JPEG")
    result = clf.predict_bytes(buf.getvalue())

    assert result["category"] == "food"
    assert result["confidence"] == pytest.approx(0.94, abs=1e-4)
    assert result["confident"] is True
    assert result["recommended_bin"] == "DEGRADABLE"
    assert "degradable bin" in result["instruction"].lower()


def test_classifier_low_confidence_omits_bin(tmp_path):
    # Index 5 = "plastic", below 0.65 threshold
    probs = np.array([0.05, 0.05, 0.05, 0.15, 0.10, 0.45, 0.15], dtype=np.float32)
    clf = WasteClassifier(threshold=0.65, model=_StubModel(probs))

    img = Image.new("RGB", (400, 300), (100, 120, 140))
    result = clf.predict(img)

    assert result["confident"] is False
    assert result["recommended_bin"] is None
    assert result["bin_key"] is None
    assert result["warning"] == LOW_CONFIDENCE_MESSAGE


def test_trained_model_loads_and_predicts_prepared_food_sample():
    if not DEFAULT_MODEL_PATH.is_file():
        pytest.skip("models/waste_classifier.keras not yet trained")

    clf = WasteClassifier(
        model_path=DEFAULT_MODEL_PATH,
        history_path=DEFAULT_HISTORY_PATH,
    )
    assert clf.labels == load_labels()
    assert len(clf.labels) == 7
    assert 0.50 <= clf.threshold <= 0.90

    from src.preprocessing import open_image_path, preprocess_image

    food_test_dir = PREPARED_DIR / "test" / "food"
    food_paths = sorted(food_test_dir.glob("*.jpg"))
    assert len(food_paths) > 0

    batch = []
    for p in food_paths:
        with open_image_path(p) as img:
            batch.append(preprocess_image(img))
    probs_batch = np.asarray(clf.model.predict(np.stack(batch), batch_size=32, verbose=0), dtype=np.float32)
    food_idx = clf.labels.index("food")
    food_recall = float((np.argmax(probs_batch, axis=1) == food_idx).mean())
    assert food_recall >= 0.80, f"Expected >= 80% recall on held-out food test split, got {food_recall:.2%}"

    res = clf.predict_path(food_paths[0])
    assert set(res["probabilities"].keys()) == set(clf.labels)
    assert sum(res["probabilities"].values()) == pytest.approx(1.0, abs=1e-3)
    assert res["category"] in clf.labels
    if res["confident"]:
        assert res["recommended_bin"] in {"DEGRADABLE", "NON-DEGRADABLE"}
    else:
        assert res["recommended_bin"] is None
        assert res["warning"] == LOW_CONFIDENCE_MESSAGE
