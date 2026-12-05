"""End-to-end Streamlit UI tests for Smart Waste Segregation Assistant."""

from __future__ import annotations

import io
import pytest
from PIL import Image
from streamlit.testing.v1 import AppTest

import app as waste_app
from src.bin_classifier import LOW_CONFIDENCE_MESSAGE, recommend_disposal
from src.data_loader import load_labels
from src.inference import DEFAULT_MODEL_PATH, get_classifier


def _jpeg_bytes(color=(210, 180, 40), size=(360, 480)) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", size, color).save(buf, format="JPEG")
    return buf.getvalue()


def test_app_boots_cleanly_without_legacy_complexity():
    at = AppTest.from_file("app.py", default_timeout=20).run()
    assert not at.exception
    titles = [t.value for t in at.title]
    assert any("Smart Waste Segregation Assistant" in t for t in titles)
    # Single simplified page: no model selector, no dashboard/history tabs or CSV downloads.
    assert len(at.selectbox) == 0
    assert len(at.sidebar) == 0


def test_sync_active_image_handles_upload_and_camera_inputs(monkeypatch):
    state = {}
    monkeypatch.setattr(waste_app.st, "session_state", state)
    waste_app._init_state()

    up_bytes = _jpeg_bytes((10, 200, 10), (300, 400))
    waste_app._sync_active_image(up_bytes, None)
    assert state["active_image_bytes"] == up_bytes
    assert state["active_source"] == "Uploaded Image"

    cam_bytes = _jpeg_bytes((40, 40, 220), (480, 360))
    waste_app._sync_active_image(up_bytes, cam_bytes)
    assert state["active_image_bytes"] == cam_bytes
    assert state["active_source"] == "Camera Photo"

    # Removing camera falls back to upload; removing both clears active image.
    waste_app._sync_active_image(up_bytes, None)
    assert state["active_image_bytes"] == up_bytes
    assert state["active_source"] == "Uploaded Image"

    waste_app._sync_active_image(None, None)
    assert state["active_image_bytes"] is None


def test_render_result_high_and_low_confidence_paths(monkeypatch):
    import src.inference as inf

    labels = load_labels()
    base_probs = {lbl: 0.01 for lbl in labels}

    def _run_classify_button(stub_result: dict) -> AppTest:
        class _DummyClf:
            def predict_bytes(self, data: bytes) -> dict:
                assert len(data) > 0
                return stub_result

        monkeypatch.setattr(inf, "get_classifier", lambda *args, **kwargs: _DummyClf())
        at = AppTest.from_file("app.py", default_timeout=20)
        at.run()
        img_bytes = _jpeg_bytes()
        at.session_state["active_image_bytes"] = img_bytes
        at.session_state["active_source"] = "Uploaded Image"
        at.run()
        at.button("classify_waste_btn").click().run()
        return at

    food_res = {**recommend_disposal("food", 0.94, 0.60), "probabilities": {**base_probs, "food": 0.94}}
    at_food = _run_classify_button(food_res)
    assert not at_food.exception
    assert any("DEGRADABLE" in s.value for s in at_food.success)
    assert not any("NON-DEGRADABLE" in i.value for i in at_food.info)

    plastic_res = {**recommend_disposal("plastic", 0.89, 0.60), "probabilities": {**base_probs, "plastic": 0.89}}
    at_plastic = _run_classify_button(plastic_res)
    assert not at_plastic.exception
    assert any("NON-DEGRADABLE" in i.value for i in at_plastic.info)

    uncertain_res = {**recommend_disposal("trash", 0.42, 0.60), "probabilities": {**base_probs, "trash": 0.42}}
    at_low = _run_classify_button(uncertain_res)
    assert not at_low.exception
    assert any(LOW_CONFIDENCE_MESSAGE in w.value for w in at_low.warning)
    assert not any("DEGRADABLE" in el.value for el in [*at_low.success, *at_low.info])


def test_real_classifier_upload_bytes_e2e():
    from src.data_loader import PREPARED_DIR

    if not DEFAULT_MODEL_PATH.is_file():
        pytest.skip("models/waste_classifier.keras not yet trained")

    clf = get_classifier()
    res = clf.predict_bytes(_jpeg_bytes((180, 140, 80), (400, 300)))
    assert res["category"] in clf.labels
    assert 0.0 <= res["confidence"] <= 1.0

    # Unmocked AppTest flow matching live UI output against WasteClassifier predictions.
    food_sample = next(
        p for p in sorted((PREPARED_DIR / "test" / "food").glob("*.jpg"))
        if clf.predict_path(p)["recommended_bin"] == "DEGRADABLE"
    )
    plastic_sample = next(
        p for p in sorted((PREPARED_DIR / "test" / "plastic").glob("*.jpg"))
        if clf.predict_path(p)["recommended_bin"] == "NON-DEGRADABLE"
    )

    for sample_path in (food_sample, plastic_sample):
        raw_bytes = sample_path.read_bytes()
        expected = clf.predict_bytes(raw_bytes)
        at = AppTest.from_file("app.py", default_timeout=30)
        at.run()
        at.session_state["active_image_bytes"] = raw_bytes
        at.session_state["active_source"] = "Uploaded Image"
        at.run()
        at.button("classify_waste_btn").click().run()
        assert not at.exception
        assert len(at.metric) == 2
        assert at.metric[0].value == expected["category"].title()
        banners = [el.value for el in [*at.success, *at.info]]
        assert any(f"Recommended Bin: {expected['recommended_bin']}" in b for b in banners)
