"""Tests for EXIF-safe square-padding image preprocessing."""

from __future__ import annotations

import io
import numpy as np
import pytest
from PIL import Image, ImageOps

from src.preprocessing import (
    IMG_SIZE,
    MAX_IMAGE_BYTES,
    PAD_COLOR,
    open_image_bytes,
    open_image_path,
    pad_to_square,
    preprocess_for_training_uint8,
    preprocess_image,
)


def _jpeg_bytes(img: Image.Image) -> bytes:
    buf = io.BytesIO()
    img.save(buf, format="JPEG")
    return buf.getvalue()


def test_pad_to_square_preserves_aspect_ratio_portrait_and_landscape():
    portrait = Image.new("RGB", (300, 600), (200, 40, 40))
    padded_p = pad_to_square(portrait)
    assert padded_p.size == IMG_SIZE
    arr_p = np.asarray(padded_p)
    assert tuple(arr_p[10, 10]) == PAD_COLOR  # left border padded gray
    assert tuple(arr_p[10, -10]) == PAD_COLOR  # right border padded gray
    assert arr_p[112, 112, 0] > 180  # center content preserved

    landscape = Image.new("RGB", (800, 200), (30, 180, 50))
    padded_l = pad_to_square(landscape)
    assert padded_l.size == IMG_SIZE
    arr_l = np.asarray(padded_l)
    assert tuple(arr_l[10, 112]) == PAD_COLOR  # top border padded gray
    assert tuple(arr_l[-10, 112]) == PAD_COLOR  # bottom border padded gray
    assert arr_l[112, 112, 1] > 160


def test_preprocess_training_uint8_matches_inference_float32():
    img = Image.new("RGBA", (320, 480), (10, 120, 220, 180))
    u8 = preprocess_for_training_uint8(img)
    f32 = preprocess_image(img)
    assert u8.dtype == np.uint8
    assert f32.dtype == np.float32
    assert u8.shape == (224, 224, 3)
    assert np.array_equal(u8.astype(np.float32), f32)


def test_open_image_bytes_applies_exif_orientation_and_validation():
    img = Image.new("RGB", (40, 80), (250, 10, 10))
    exif = Image.Exif()
    exif[0x0112] = 6  # Rotate 270 CW / needs transpose to 80x40
    buf = io.BytesIO()
    img.save(buf, format="JPEG", exif=exif)
    opened = open_image_bytes(buf.getvalue())
    assert opened.size == (80, 40)

    with pytest.raises(ValueError, match="No image data"):
        open_image_bytes(b"")
    with pytest.raises(ValueError, match="larger than 10 MB"):
        open_image_bytes(b"a" * (MAX_IMAGE_BYTES + 1))
    with pytest.raises(ValueError, match="valid image"):
        open_image_bytes(b"not-a-valid-image")


def test_open_image_path_loads_from_disk(tmp_path):
    p = tmp_path / "sample.jpg"
    p.write_bytes(_jpeg_bytes(Image.new("RGB", (64, 64), (10, 200, 10))))
    loaded = open_image_path(p)
    assert loaded.mode == "RGB"
    assert loaded.size == (64, 64)
