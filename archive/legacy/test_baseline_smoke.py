"""
Smoke tests for baseline model, preprocessing, and label mapping.
"""

import sys
import os
from pathlib import Path
import numpy as np
from PIL import Image
# Standard library and dependencies

REPO_ROOT = Path(__file__).resolve().parent
DEPLOYMENT_DIR = REPO_ROOT / "Deployment"
sys.path.insert(0, str(DEPLOYMENT_DIR))

from utils import gen_labels, preprocess, model_arc, load_baseline_model

def test_gen_labels():
    labels = gen_labels()
    assert isinstance(labels, dict)
    assert len(labels) == 6
    expected = {0: "cardboard", 1: "glass", 2: "metal", 3: "paper", 4: "plastic", 5: "trash"}
    assert labels == expected

def test_model_loading_and_architecture():
    model = load_baseline_model()
    assert model is not None
    assert model.input_shape == (None, 300, 300, 3)
    assert model.output_shape == (None, 6)
    assert model.count_params() == 2843910

def test_preprocessing_rgb():
    img = Image.new("RGB", (500, 400), color=(128, 64, 32))
    arr = preprocess(img)
    assert arr.shape == (300, 300, 3)
    assert arr.dtype == np.float32
    assert 0.0 <= arr.min() and arr.max() <= 1.0

def test_preprocessing_rgba_and_grayscale():
    # Test RGBA conversion
    img_rgba = Image.new("RGBA", (200, 200), color=(10, 20, 30, 255))
    arr_rgba = preprocess(img_rgba)
    assert arr_rgba.shape == (300, 300, 3)

    # Test Grayscale conversion
    img_gray = Image.new("L", (150, 150), color=120)
    arr_gray = preprocess(img_gray)
    assert arr_gray.shape == (300, 300, 3)

def test_inference_probability_distribution():
    model = load_baseline_model()
    dummy = np.zeros((1, 300, 300, 3), dtype=np.float32)
    preds = model.predict(dummy, verbose=0)
    assert preds.shape == (1, 6)
    assert np.isclose(np.sum(preds[0]), 1.0, atol=1e-4)
    assert (preds[0] >= 0.0).all()

def test_sample_image_inference():
    model = load_baseline_model()
    labels = gen_labels()
    sample_path = REPO_ROOT / "visualize" / "plastic25.jpg"
    assert sample_path.exists()

    with Image.open(sample_path) as img:
        arr = preprocess(img)
    
    preds = model.predict(arr[np.newaxis, ...], verbose=0)[0]
    top_label = labels[np.argmax(preds)]
    top_conf = float(np.max(preds))

    assert top_label == "plastic"
    assert top_conf > 0.90

if __name__ == "__main__":
    print("Running smoke tests manually...")
    test_gen_labels()
    print("[PASS] test_gen_labels")
    test_model_loading_and_architecture()
    print("[PASS] test_model_loading_and_architecture")
    test_preprocessing_rgb()
    print("[PASS] test_preprocessing_rgb")
    test_preprocessing_rgba_and_grayscale()
    print("[PASS] test_preprocessing_rgba_and_grayscale")
    test_inference_probability_distribution()
    print("[PASS] test_inference_probability_distribution")
    test_sample_image_inference()
    print("[PASS] test_sample_image_inference")
    print("\nALL SMOKE TESTS PASSED SUCCESSFULLY!")

