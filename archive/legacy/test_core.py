"""
Tests for the upgraded Smart Waste Segregation modules.
Run from the repository root:
    python -m pytest tests test_baseline_smoke.py -v
"""

import http.client
import io
import json
import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image, ImageDraw

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(REPO_ROOT / "src"), str(REPO_ROOT / "Deployment")]

import common
import disposal
import history
import inference
import prepare_realwaste

LABELS = common.load_labels()


def _patterned_image(seed_val, size=(32, 32), brightness_offset=0):
    rng = np.random.default_rng(seed_val)
    arr = rng.integers(30, 210, size=(size[1], size[0], 3), dtype=np.int16)
    arr = np.clip(arr + brightness_offset, 0, 255).astype(np.uint8)
    return Image.fromarray(arr, mode="RGB")


def test_guidance_covers_every_label():
    for label in LABELS:
        guide = disposal.get_guidance(label)
        assert guide["stream"] and guide["steps"] and guide["caution"]


def test_preprocess_keeps_0_to_255_range_and_baseline_0_to_1():
    rgba = Image.new("RGBA", (500, 300), (200, 100, 50, 255))
    arr = inference.preprocess_mobilenet(rgba)
    assert arr.shape == (224, 224, 3) and arr.dtype == np.float32
    assert arr.max() > 1.0 and arr.max() <= 255.0

    base_arr = inference.preprocess_baseline(rgba)
    assert base_arr.shape == (300, 300, 3) and base_arr.dtype == np.float32
    assert 0.0 <= base_arr.min() and base_arr.max() <= 1.0


def test_exif_orientation_consistency(tmp_path):
    # Create an asymmetric horizontal image (top=red, bottom=blue), encode with EXIF Orientation=6 (90 deg CW).
    raw_img = Image.new("RGB", (40, 20), (0, 0, 255))
    draw = ImageDraw.Draw(raw_img)
    draw.rectangle([0, 0, 39, 9], fill=(255, 0, 0))
    exif = Image.Exif()
    exif[274] = 6  # Orientation: Rotate 90 CW when displayed
    img_path = tmp_path / "rotated.jpg"
    raw_img.save(img_path, format="JPEG", exif=exif)

    loaded = inference.open_image_path(img_path)
    decoded = inference.open_image(img_path.read_bytes())
    assert loaded.size == (20, 40)
    assert decoded.size == (20, 40)


def test_open_image_accepts_images_and_rejects_other_files():
    buffer = io.BytesIO()
    Image.new("L", (40, 30), 128).save(buffer, format="PNG")
    assert inference.open_image(buffer.getvalue()).mode == "RGB"
    with pytest.raises(ValueError):
        inference.open_image(b"not an image")


@pytest.mark.parametrize(
    "url",
    [
        "file:///etc/passwd",
        "ftp://example.com/a.jpg",
        "http://127.0.0.1/a.jpg",
        "http://192.168.1.1/a.jpg",
        "abc",
    ],
)
def test_unsafe_addresses_are_rejected(url):
    with pytest.raises(ValueError):
        inference.fetch_image_bytes(url)


def test_fetch_image_handles_http_exception(monkeypatch):
    monkeypatch.setattr(inference, "check_public_url", lambda url: None)

    class _BadOpener:
        def open(self, req, timeout=8):
            raise http.client.RemoteDisconnected("Remote end closed connection")

    monkeypatch.setattr(inference.urllib.request, "build_opener", lambda *a, **kw: _BadOpener())
    with pytest.raises(ValueError):
        inference.fetch_image_bytes("https://example.com/test.jpg")


def test_model_discovery_promotes_combined_default_and_preserves_all_models(tmp_path):
    with pytest.raises(FileNotFoundError):
        inference.find_model(tmp_path)

    models_dir = tmp_path / "models"
    weights_dir = tmp_path / "weights"
    models_dir.mkdir()
    weights_dir.mkdir()
    (models_dir / "mobilenetv2_best.keras").touch()
    (models_dir / "mobilenetv2_combined.keras").touch()
    (models_dir / "mobilenetv2_trashnet_v2.keras").touch()
    (weights_dir / "modelnew.h5").touch()

    assert inference.find_model(models_dir)[0].name == "mobilenetv2_combined.keras"
    discovered = inference.discover_models(models_dir, weights_dir=weights_dir)
    assert [m["key"] for m in discovered] == [
        "mobilenetv2_combined",
        "mobilenetv2_trashnet_v2",
        "mobilenetv2_best",
        "baseline_cnn",
    ]

    (models_dir / "mobilenetv2_combined.keras").unlink()
    assert inference.find_model(models_dir)[0].name == "mobilenetv2_trashnet_v2.keras"
    (models_dir / "mobilenetv2_trashnet_v2.keras").unlink()
    assert inference.find_model(models_dir)[0].name == "mobilenetv2_best.keras"


def test_validation_threshold_loading(tmp_path):
    hist = {
        "validation": {
            "selected_threshold": {"threshold": 0.75, "coverage": 0.82, "accepted_accuracy": 0.88}
        }
    }
    (tmp_path / "training_history_mobilenetv2_trashnet_v2.json").write_text(
        json.dumps(hist), encoding="utf-8"
    )
    thresh, meta = inference.load_validation_threshold("mobilenetv2_trashnet_v2", tmp_path)
    assert thresh == 0.75
    assert meta["accepted_accuracy"] == 0.88
    assert inference.load_validation_threshold("missing_model", tmp_path) == (None, None)

    comb_thresh, comb_meta = inference.load_validation_threshold("mobilenetv2_combined", common.RESULTS_DIR)
    v2_thresh, _ = inference.load_validation_threshold("mobilenetv2_trashnet_v2", common.RESULTS_DIR)
    orig_thresh, _ = inference.load_validation_threshold("mobilenetv2_best", common.RESULTS_DIR)
    base_thresh, _ = inference.load_validation_threshold("baseline_cnn", common.RESULTS_DIR)
    assert comb_thresh == 0.50 and comb_meta is not None
    assert v2_thresh == 0.50
    assert orig_thresh is None and base_thresh is None


def test_history_add_filter_export_clear(tmp_path):
    db = tmp_path / "h.db"
    history.add_prediction("=cmd.jpg", "glass", 0.4, 0.7, "m", {"glass": 0.4}, db_path=db)
    history.add_prediction("b.jpg", "paper", 0.9, 0.7, "m", {"paper": 0.9}, db_path=db)
    rows = history.fetch_predictions(db_path=db)
    assert [r["predicted_class"] for r in rows] == ["paper", "glass"]
    assert [r["low_confidence"] for r in rows] == [0, 1]
    assert len(history.fetch_predictions("glass", db_path=db)) == 1
    text = history.to_csv(rows)
    assert text.startswith("id,created_at") and "'=cmd.jpg" in text
    history.clear_history(db_path=db)
    assert history.fetch_predictions(db_path=db) == []


def test_split_is_disjoint_stratified_and_applies_curation_manifest():
    train, val, report = common.build_splits_with_report("trashnet", LABELS)
    assert not {p for p, _ in train} & {p for p, _ in val}
    assert not {common.file_md5(p) for p, _ in train} & {common.file_md5(p) for p, _ in val}
    assert report["excluded_file_count"] == 3
    assert report["excluded_cross_class_conflicts"] == []
    excluded_rel = {e["relative_path"] for e in report["curated_exclusions"]}
    retained_rel = {r["relative_path"] for r in report["curated_retained"]}
    assert excluded_rel == {
        "Data/Train/metal/metal91.jpg",
        "Data/Train/glass/glass176.jpg",
        "Data/Train/plastic/plastic332.jpg",
    }
    assert retained_rel == {
        "Data/Train/glass/glass115.jpg",
        "Data/Train/plastic/plastic152.jpg",
        "Data/Train/glass/glass389.jpg",
    }

    split_paths = {p for p, _ in train + val}
    for rel in excluded_rel:
        assert (REPO_ROOT / rel).exists()  # Original disk file preserved
        assert str((REPO_ROOT / rel).resolve()) not in {str(Path(p).resolve()) for p in split_paths}
    for rel in retained_rel:
        assert str((REPO_ROOT / rel).resolve()) in {str(Path(p).resolve()) for p in split_paths}

    all_samples = common.list_samples(common.TRASHNET_TRAIN, LABELS)
    assert len(train) + len(val) == len(all_samples) - 3
    assert {y for _, y in train} == {y for _, y in val} == set(range(len(LABELS)))
    for label in range(len(LABELS)):
        n_val = sum(y == label for _, y in val)
        n_all = n_val + sum(y == label for _, y in train)
        assert abs(n_val / n_all - 0.2) < 0.02
    assert common.build_splits("trashnet", LABELS) == (train, val)

    # Without curation manifest, unresolved cross-class conflict safety net excludes all 6 files
    tr_raw, va_raw, rep_raw = common.build_splits_with_report(
        "trashnet", LABELS, curation_manifest_path=None
    )
    assert rep_raw["excluded_file_count"] == 6
    assert len(rep_raw["excluded_cross_class_conflicts"]) == 3
    assert len(tr_raw) + len(va_raw) == len(all_samples) - 6


def test_prepare_realwaste_filters_validates_and_groups_near_duplicates(tmp_path):
    source = tmp_path / "download" / "RealWaste"
    folders = ["Cardboard", "Glass", "Metal", "Paper", "Plastic", "Miscellaneous Trash", "Vegetation"]
    for n, folder in enumerate(folders):
        (source / folder).mkdir(parents=True)
        for i in range(12):
            _patterned_image(n * 100 + i).save(source / folder / f"{n}_{i}.png")

    # Add an exact duplicate (skipped), a near-duplicate in Glass (grouped with 1_0), and a corrupt file (skipped).
    (source / "Glass" / "copy_exact.png").write_bytes((source / "Glass" / "1_0.png").read_bytes())
    _patterned_image(100, brightness_offset=3).save(source / "Glass" / "1_0_near.png")
    (source / "Paper" / "corrupt.jpg").write_bytes(b"corrupted-image-bytes")

    out = tmp_path / "prepared"
    manifest = prepare_realwaste.prepare(source.parent, out=out, existing_dirs=())
    assert len(manifest) == 73  # 6 * 12 + 1 near-duplicate (exact copy + corrupt + Vegetation excluded)
    assert len({m["md5"] for m in manifest}) == 73

    # Verify the near-duplicate pair stayed in the exact same split.
    glass_1_0 = next(m for m in manifest if m["file"] == "1_0.png")
    glass_1_0_near = next(m for m in manifest if m["file"] == "1_0_near.png")
    assert glass_1_0["cluster_id"] == glass_1_0_near["cluster_id"]
    assert glass_1_0["split"] == glass_1_0_near["split"]
    assert not (out / "train" / "vegetation").exists()

    with pytest.raises(SystemExit):
        prepare_realwaste.prepare(source.parent, out=out, existing_dirs=())
    again = prepare_realwaste.prepare(source.parent, out=out, overwrite=True, existing_dirs=())
    assert again == manifest

    train, val = common.build_splits("combined", LABELS, realwaste_dir=out)
    assert len(train) > 84 and len(val) > 18
    assert not any(str(out / "test") in p for p, _ in train + val)


def test_threshold_table_and_validation_selection():
    row = common.threshold_table([0.9, 0.8, 0.4, 0.3], [True, False, True, False], (0.5,))[0]
    assert row == {"threshold": 0.5, "coverage": 0.5, "accepted_accuracy": 0.5, "flagged_accuracy": 0.5}

    sel = common.select_validation_threshold(
        [0.95, 0.90, 0.85, 0.72, 0.65, 0.55],
        [True, True, True, True, False, False],
        thresholds=(0.50, 0.60, 0.70, 0.80, 0.90),
        target_accuracy=0.85,
        min_coverage=0.50,
    )
    assert sel["threshold"] == 0.70


def test_metrics():
    metrics = common.compute_metrics([0, 1, 2, 2], [0, 1, 2, 0], LABELS)
    assert metrics["accuracy"] == 0.75
    assert len(metrics["per_class"]) == 6 and len(metrics["confusion_matrix"]) == 6


def test_saved_model_predicts_six_classes():
    tf = pytest.importorskip("tensorflow")
    path, _ = inference.find_model(common.MODELS_DIR)
    model = tf.keras.models.load_model(str(path))
    with Image.open(REPO_ROOT / "visualize" / "cardboard15.jpg") as image:
        batch = inference.preprocess_mobilenet(image)[np.newaxis, ...]
    probs = model.predict(batch, verbose=0)[0]
    assert probs.shape == (6,) and np.isclose(probs.sum(), 1.0, atol=1e-4)


@pytest.mark.parametrize("page", ["Classify", "History", "Dashboard"])
def test_app_pages_open_isolated_db(page, tmp_path, monkeypatch):
    pytest.importorskip("streamlit")
    from streamlit.testing.v1 import AppTest

    test_db = tmp_path / "test_predictions.db"
    monkeypatch.setenv("WASTE_HISTORY_DB", str(test_db))
    monkeypatch.setattr(history, "DEFAULT_DB", test_db)
    app = AppTest.from_file(str(REPO_ROOT / "Deployment" / "app.py"), default_timeout=60)
    app.run()
    app.sidebar.radio[0].set_value(page).run()
    assert not app.exception
    assert not (REPO_ROOT / "history" / "predictions.db").exists()


def test_prepare_realwaste_9_classes_split_invariants(tmp_path):
    source = tmp_path / "rw_raw" / "RealWaste"
    nine_folders = [
        "Cardboard",
        "Food Organics",
        "Glass",
        "Metal",
        "Miscellaneous Trash",
        "Paper",
        "Plastic",
        "Textile Trash",
        "Vegetation",
    ]
    for n, folder in enumerate(nine_folders):
        (source / folder).mkdir(parents=True)
        for i in range(20):
            _patterned_image(n * 200 + i).save(source / folder / f"{folder.lower().replace(' ', '_')}_{i}.jpg")

    # Near-duplicate pair in Metal + exact duplicate in Paper
    _patterned_image(3 * 200, brightness_offset=2).save(source / "Metal" / "metal_near_copy.jpg")
    (source / "Paper" / "paper_exact_copy.jpg").write_bytes((source / "Paper" / "paper_0.jpg").read_bytes())

    out = tmp_path / "RealWaste"
    manifest = prepare_realwaste.prepare(source.parent, out=out, existing_dirs=())
    report = json.loads((out / "prep_report.json").read_text(encoding="utf-8"))

    assert set(report["ignored_source_classes"]) == {"Food Organics", "Textile Trash", "Vegetation"}
    for excluded in ("food organics", "textile trash", "vegetation"):
        assert not (out / "train" / excluded).exists()
        assert not (out / "val" / excluded).exists()
        assert not (out / "test" / excluded).exists()

    # Check 70/15/15 split and zero MD5 or cluster leakage across splits
    split_clusters = {"train": set(), "val": set(), "test": set()}
    split_md5s = {"train": set(), "val": set(), "test": set()}
    for row in manifest:
        split_clusters[row["split"]].add(row["cluster_id"])
        split_md5s[row["split"]].add(row["md5"])

    assert not (split_clusters["train"] & split_clusters["val"])
    assert not (split_clusters["train"] & split_clusters["test"])
    assert not (split_clusters["val"] & split_clusters["test"])
    assert not (split_md5s["train"] & split_md5s["val"])
    assert not (split_md5s["train"] & split_md5s["test"])
    assert not (split_md5s["val"] & split_md5s["test"])

    for label in LABELS:
        tr_n = sum(1 for r in manifest if r["label"] == label and r["split"] == "train")
        va_n = sum(1 for r in manifest if r["label"] == label and r["split"] == "val")
        te_n = sum(1 for r in manifest if r["label"] == label and r["split"] == "test")
        assert tr_n >= 13 and va_n >= 3 and te_n >= 3

    # Combined train/val split must never contain test images
    train_s, val_s = common.build_splits("combined", LABELS, realwaste_dir=out)
    assert all(str(out / "test") not in p for p, _ in train_s + val_s)


def test_evaluate_models_supports_separate_realwaste_test(tmp_path, monkeypatch):
    import evaluate_models

    rw_test = tmp_path / "rw_test"
    for idx, label in enumerate(LABELS):
        (rw_test / label).mkdir(parents=True)
        for j in range(2):
            _patterned_image(idx * 50 + j).save(rw_test / label / f"{label}_{j}.jpg")

    fake_out = tmp_path / "eval_out"
    monkeypatch.setattr(evaluate_models, "OUTPUT_DIR", fake_out)
    monkeypatch.setattr(evaluate_models, "TEST_SETS", {"RealWaste test": rw_test})

    class _DummyModel:
        def predict_on_batch(self, batch):
            probs = np.zeros((len(batch), len(LABELS)), dtype=np.float32)
            probs[:, 0] = 0.8
            probs[:, 1:] = 0.04
            return probs

        def predict(self, batch, verbose=0):
            return self.predict_on_batch(batch)

    dummy_path = tmp_path / "mobilenetv2_best.keras"
    dummy_path.write_bytes(b"stub")
    monkeypatch.setattr(
        evaluate_models,
        "available_models",
        lambda: [("mobilenetv2_best", "MobileNetV2 (original)", dummy_path, lambda: _DummyModel(), inference.preprocess_mobilenet)],
    )
    evaluate_models.main()

    metrics = json.loads((fake_out / "metrics.json").read_text(encoding="utf-8"))
    assert len(metrics["runs"]) == 1
    assert metrics["runs"][0]["test_set"] == "RealWaste test"
    assert metrics["runs"][0]["n"] == 12
    assert len(metrics["runs"][0]["per_class"]) == 6
    assert (fake_out / "confusion_mobilenetv2_best__realwaste.png").exists()


def test_all_four_models_discover_load_and_predict_both_test_sets():
    tf = pytest.importorskip("tensorflow")
    from utils import load_baseline_model

    models = inference.discover_models(common.MODELS_DIR, weights_dir=REPO_ROOT / "weights")
    assert [m["key"] for m in models] == [
        "mobilenetv2_combined",
        "mobilenetv2_trashnet_v2",
        "mobilenetv2_best",
        "baseline_cnn",
    ]
    assert inference.find_model(common.MODELS_DIR)[0].name == "mobilenetv2_combined.keras"

    trashnet_sample = REPO_ROOT / "Data" / "Test" / "cardboard" / "cardboard353.jpg"
    realwaste_samples = sorted((REPO_ROOT / "Data" / "RealWaste" / "test" / "trash").glob("*.jpg"))
    assert trashnet_sample.exists() and realwaste_samples
    rep_images = [
        inference.open_image(trashnet_sample.read_bytes()),
        inference.open_image(realwaste_samples[0].read_bytes()),
    ]

    for entry in models:
        if entry["model_type"] == "baseline":
            model = load_baseline_model(str(entry["path"]))
            prep = inference.preprocess_baseline
        else:
            model = tf.keras.models.load_model(str(entry["path"]))
            prep = inference.preprocess_mobilenet

        for image in rep_images:
            probs = model.predict(prep(image)[np.newaxis, ...], verbose=0)[0]
            assert probs.shape == (6,)
            assert np.isclose(probs.sum(), 1.0, atol=1e-4)
            assert (probs >= 0.0).all()
            pred_label = LABELS[int(np.argmax(probs))]
            assert disposal.get_guidance(pred_label)["stream"]


def test_threshold_ui_labels_fallback_and_validation_selected(tmp_path, monkeypatch):
    pytest.importorskip("streamlit")
    from streamlit.testing.v1 import AppTest

    test_db = tmp_path / "thresh_ui.db"
    monkeypatch.setenv("WASTE_HISTORY_DB", str(test_db))
    monkeypatch.setattr(history, "DEFAULT_DB", test_db)

    # 1. Promoted repo state: mobilenetv2_combined.keras is default (index 0) with 0.50 val-selected threshold.
    app1 = AppTest.from_file(str(REPO_ROOT / "Deployment" / "app.py"), default_timeout=60)
    app1.run()
    assert not app1.exception
    assert app1.sidebar.selectbox[0].value == 0
    captions1 = "\n".join(c.value for c in app1.sidebar.caption)
    assert "mobilenetv2_combined.keras" in captions1
    assert "Validation-selected (50%)" in captions1
    assert "Uncalibrated fallback" not in captions1
    assert app1.sidebar.slider[0].value == 0.50

    # Switching to MobileNetV2 (original) at index 2 restores its uncalibrated 0.60 fallback.
    app1.sidebar.selectbox[0].set_value(2).run()
    captions_orig = "\n".join(c.value for c in app1.sidebar.caption)
    assert "mobilenetv2_best.keras" in captions_orig
    assert "Uncalibrated fallback (60%)" in captions_orig
    assert app1.sidebar.slider[0].value == inference.FALLBACK_THRESHOLD

    # 2. Isolated custom threshold verification (0.75 in validation history)
    fake_models = tmp_path / "models"
    fake_models.mkdir()
    (fake_models / "mobilenetv2_trashnet_v2.keras").write_bytes(b"stub")
    fake_weights = tmp_path / "weights"
    fake_weights.mkdir()
    fake_results = tmp_path / "results"
    fake_results.mkdir()
    (fake_results / "training_history_mobilenetv2_trashnet_v2.json").write_text(
        json.dumps({
            "validation": {
                "selected_threshold": {
                    "threshold": 0.75,
                    "accepted_accuracy": 0.89,
                    "coverage": 0.78,
                }
            }
        }),
        encoding="utf-8",
    )

    monkeypatch.setenv("WASTE_MODELS_DIR", str(fake_models))
    monkeypatch.setenv("WASTE_WEIGHTS_DIR", str(fake_weights))
    monkeypatch.setenv("WASTE_RESULTS_DIR", str(fake_results))
    app2 = AppTest.from_file(str(REPO_ROOT / "Deployment" / "app.py"), default_timeout=60)
    app2.run()
    captions2 = "\n".join(c.value for c in app2.sidebar.caption)
    assert "Validation-selected (75%)" in captions2
    assert "Uncalibrated fallback" not in captions2
    assert app2.sidebar.slider[0].value == 0.75


def test_app_end_to_end_classify_switch_history_and_dashboard(tmp_path, monkeypatch):
    pytest.importorskip("tensorflow")
    pytest.importorskip("streamlit")
    from streamlit.testing.v1 import AppTest

    test_db = tmp_path / "e2e_predictions.db"
    monkeypatch.setenv("WASTE_HISTORY_DB", str(test_db))
    monkeypatch.setattr(history, "DEFAULT_DB", test_db)

    sample_bytes = (REPO_ROOT / "Data" / "Test" / "cardboard" / "cardboard353.jpg").read_bytes()
    url_key = "https://example.invalid/cardboard353.jpg"

    app = AppTest.from_file(str(REPO_ROOT / "Deployment" / "app.py"), default_timeout=90).run()
    assert not app.exception
    assert app.sidebar.selectbox[0].value == 0
    assert app.sidebar.slider[0].value == 0.50

    # Feed image bytes cleanly via session url_cache so full Classify button flow executes without network.
    app.radio[0].set_value("Web link")
    app.session_state["url_cache"] = {url_key: {"ok": True, "data": sample_bytes}}
    app.run()
    app.text_input[0].set_value(url_key).run()
    classify_btn = next(b for b in app.button if b.label == "Classify")
    classify_btn.click().run()
    assert not app.exception
    assert app.success and not app.warning
    assert any("How to dispose of it" in s.value for s in app.subheader)

    rows = history.fetch_predictions(db_path=test_db)
    assert len(rows) == 1
    assert rows[0]["model_name"] == "MobileNetV2 (TrashNet + RealWaste)"
    assert rows[0]["threshold"] == 0.50
    assert rows[0]["low_confidence"] == 0

    # Raising slider above predicted confidence (0.7484 -> 0.90) triggers manual verification warning.
    app.sidebar.slider[0].set_value(0.90).run()
    assert app.warning and "Not sure" in app.warning[0].value

    # Switching model clears stale prediction display and switches threshold safely.
    app.sidebar.selectbox[0].set_value(2).run()  # MobileNetV2 (original)
    assert not app.success and not app.warning
    assert app.sidebar.slider[0].value == 0.60
    assert "mobilenetv2_best.keras" in "\n".join(c.value for c in app.sidebar.caption)

    app.sidebar.selectbox[0].set_value(3).run()  # Baseline Custom CNN (original)
    assert app.sidebar.slider[0].value == 0.60
    app.sidebar.selectbox[0].set_value(1).run()  # MobileNetV2 (TrashNet, fixed split)
    assert app.sidebar.slider[0].value == 0.50

    # History page displays isolated SQLite row and CSV export works cleanly.
    app.sidebar.radio[0].set_value("History").run()
    assert not app.exception
    assert len(app.dataframe) == 1 and len(app.dataframe[0].value) == 1
    assert "predicted_class" in history.to_csv(rows)

    # Dashboard renders both test sets and all 4 models cleanly.
    app.sidebar.radio[0].set_value("Dashboard").run()
    assert not app.exception
    assert len(app.dataframe) == 3
    test_set_box = app.selectbox[0]
    assert set(test_set_box.options) == {"TrashNet test", "RealWaste test"}
    test_set_box.set_value("RealWaste test").run()
    assert not app.exception
    assert len(app.dataframe[0].value) == 4
    assert not (REPO_ROOT / "history" / "predictions.db").exists()
