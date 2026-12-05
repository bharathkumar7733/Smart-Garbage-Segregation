"""Tests for the two-bin (DEGRADABLE vs NON-DEGRADABLE) mapping and dataset loader."""

from __future__ import annotations

import json
import numpy as np
import pytest
from PIL import Image

from src.bin_classifier import (
    BIN_MAPPING,
    DISPOSAL_INSTRUCTIONS,
    LOW_CONFIDENCE_MESSAGE,
    get_bin,
    recommend_disposal,
)
from src.data_loader import (
    load_labels,
    prepare_seven_class_dataset,
    select_validation_threshold,
)


def test_labels_match_exact_seven_classes():
    labels = load_labels()
    assert labels == ["cardboard", "food", "glass", "metal", "paper", "plastic", "trash"]
    assert set(BIN_MAPPING.keys()) == set(labels)
    assert set(DISPOSAL_INSTRUCTIONS.keys()) == set(labels)


@pytest.mark.parametrize("category", ["food", "paper", "cardboard"])
def test_degradable_classes_map_correctly(category):
    assert get_bin(category) == "degradable"
    rec = recommend_disposal(category=category, confidence=0.94, threshold=0.60)
    assert rec["confident"] is True
    assert rec["recommended_bin"] == "DEGRADABLE"
    assert "degradable bin" in rec["instruction"].lower()
    assert rec["warning"] is None


@pytest.mark.parametrize("category", ["plastic", "glass", "metal", "trash"])
def test_non_degradable_classes_map_correctly(category):
    assert get_bin(category) == "non-degradable"
    rec = recommend_disposal(category=category, confidence=0.88, threshold=0.60)
    assert rec["confident"] is True
    assert rec["recommended_bin"] == "NON-DEGRADABLE"
    assert "non-degradable bin" in rec["instruction"].lower()
    assert rec["warning"] is None


def test_low_confidence_triggers_manual_check_and_no_bin():
    rec = recommend_disposal(category="food", confidence=0.45, threshold=0.60)
    assert rec["confident"] is False
    assert rec["bin_key"] is None
    assert rec["recommended_bin"] is None
    assert rec["warning"] == LOW_CONFIDENCE_MESSAGE
    assert LOW_CONFIDENCE_MESSAGE == "Unable to identify this item confidently. Please check it manually."


def test_unknown_category_raises():
    with pytest.raises(ValueError, match="Unknown waste category"):
        get_bin("textile")


def _write_colored_jpeg(path, color, size=(32, 32)):
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", size, color).save(path, format="JPEG")


def test_prepare_seven_class_dataset_isolated_and_zero_leakage(tmp_path):
    labels_file = tmp_path / "Labels.txt"
    labels_file.write_text("\n".join(["cardboard", "food", "glass", "metal", "paper", "plastic", "trash"]), encoding="utf-8")

    tn_train = tmp_path / "TrashNetTrain"
    tn_test = tmp_path / "TrashNetTest"
    rw_src = tmp_path / "RealWasteSrc"
    out_dir = tmp_path / "prepared"

    # Build 6-class TrashNet mock data (5 images/class) + one curated exclusion.
    for c_idx, cls in enumerate(["cardboard", "glass", "metal", "paper", "plastic", "trash"]):
        for i in range(5):
            color = ((c_idx * 37 + i * 23) % 255, (i * 51 + 20) % 255, (c_idx * 41 + 60) % 255)
            _write_colored_jpeg(tn_train / cls / f"{cls}{i}.jpg", color)
        _write_colored_jpeg(tn_test / cls / f"test_{cls}.jpg", ((c_idx * 50) % 255, 10, 240))

    manifest_file = tmp_path / "curation_manifest.json"
    manifest_file.write_text(
        json.dumps({"resolutions": [{"exclude": {"relative_path": "TrashNetTrain/metal/metal0.jpg"}}]}),
        encoding="utf-8",
    )

    rw_map = {
        "Cardboard": "cardboard",
        "Food Organics": "food",
        "Glass": "glass",
        "Metal": "metal",
        "Paper": "paper",
        "Plastic": "plastic",
        "Miscellaneous Trash": "trash",
    }
    for rw_idx, rw_folder in enumerate(rw_map):
        for i in range(6):
            color = ((rw_idx * 29 + i * 31 + 100) % 255, (rw_idx * 17 + i * 40) % 255, (i * 47 + 15) % 255)
            _write_colored_jpeg(rw_src / rw_folder / f"{rw_folder}_{i}.jpg", color)
    # Ignored classes must not enter prepared output.
    _write_colored_jpeg(rw_src / "Vegetation" / "veg_0.jpg", (20, 220, 20))
    _write_colored_jpeg(rw_src / "Textile Trash" / "tex_0.jpg", (180, 20, 180))

    report = prepare_seven_class_dataset(
        realwaste_source=rw_src,
        trashnet_train_dir=tn_train,
        trashnet_test_dir=tn_test,
        curation_manifest=manifest_file,
        output_dir=out_dir,
        labels_path=labels_file,
        overwrite=True,
    )
    assert report["verification"]["corrupt_images"] == 0
    assert report["verification"]["excluded_files_present"] == 0
    assert all(v == 0 for v in report["verification"]["md5_overlaps"].values())
    assert all(v == 0 for v in report["verification"]["near_duplicate_overlaps"].values())
    assert report["stats"]["ignored_source_classes"] == {"Textile Trash": 1, "Vegetation": 1}
    assert sum(report["counts_by_split_and_class"][s]["food"] for s in ("train", "validation", "test")) == 6
    assert (out_dir / "manifest.csv").is_file()
    assert (out_dir / "prep_report.json").is_file()


def test_select_validation_threshold_picks_lowest_meeting_target():
    y_true = np.array([0, 1, 2, 3, 4, 5, 6, 0, 1, 2])
    probs = np.zeros((10, 7), dtype=np.float32)
    for i in range(8):
        probs[i, y_true[i]] = 0.72
        probs[i, (y_true[i] + 1) % 7] = 0.28
    # Two lower-confidence errors
    probs[8, 6] = 0.52
    probs[8, 1] = 0.48
    probs[9, 5] = 0.54
    probs[9, 2] = 0.46

    chosen, rows = select_validation_threshold(y_true, probs, target_accuracy=0.85, min_coverage=0.50)
    assert chosen == 0.55
    assert any(r["threshold"] == chosen and r["accepted_accuracy"] == 1.0 for r in rows)
