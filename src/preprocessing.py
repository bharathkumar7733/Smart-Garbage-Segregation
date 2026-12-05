"""Consistent EXIF-safe square-padding preprocessing for training, evaluation, and UI."""

import io
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

IMG_SIZE = (224, 224)
# Neutral gray maps close to 0.0 after MobileNetV2's Rescaling(1/127.5, offset=-1.0),
# avoiding high-contrast artificial borders on padded portrait or landscape photos.
PAD_COLOR = (128, 128, 128)
MAX_IMAGE_BYTES = 10 * 1024 * 1024
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def open_image_path(path: str | Path) -> Image.Image:
    """Open an image file from disk, apply EXIF orientation, and convert to RGB."""
    with Image.open(path) as image:
        image.load()
        return ImageOps.exif_transpose(image).convert("RGB")


def open_image_bytes(data: bytes) -> Image.Image:
    """Validate uploaded/captured image bytes, apply EXIF orientation, and return RGB."""
    if not data:
        raise ValueError("No image data provided.")
    if len(data) > MAX_IMAGE_BYTES:
        raise ValueError("Image is larger than 10 MB.")
    try:
        with Image.open(io.BytesIO(data)) as image:
            image.load()
            return ImageOps.exif_transpose(image).convert("RGB")
    except Exception as exc:
        raise ValueError("The uploaded file could not be read as a valid image.") from exc


def pad_to_square(
    image: Image.Image,
    target_size: tuple[int, int] = IMG_SIZE,
    fill_color: tuple[int, int, int] = PAD_COLOR,
) -> Image.Image:
    """
    Resize an image while preserving aspect ratio, then center-pad onto a square canvas.
    Prevents distortion on portrait (9:16), landscape (16:9 / 4:3), and square inputs.
    """
    rgb = ImageOps.exif_transpose(image).convert("RGB")
    resample = getattr(Image, "Resampling", Image).LANCZOS
    target_w, target_h = target_size
    src_w, src_h = rgb.size
    if src_w <= 0 or src_h <= 0:
        raise ValueError("Image has non-positive dimensions.")

    scale = min(target_w / src_w, target_h / src_h)
    new_w = max(1, min(target_w, round(src_w * scale)))
    new_h = max(1, min(target_h, round(src_h * scale)))
    resized = rgb.resize((new_w, new_h), resample=resample)

    canvas = Image.new("RGB", (target_w, target_h), fill_color)
    offset_x = (target_w - new_w) // 2
    offset_y = (target_h - new_h) // 2
    canvas.paste(resized, (offset_x, offset_y))
    return canvas


def preprocess_for_training_uint8(image: Image.Image) -> np.ndarray:
    """PIL image -> uint8 (224, 224, 3) array in [0, 255] using square padding."""
    return np.asarray(pad_to_square(image), dtype=np.uint8)


def preprocess_image(image: Image.Image) -> np.ndarray:
    """
    PIL image -> float32 (224, 224, 3) array in [0.0, 255.0] using square padding.
    Matches preprocess_for_training_uint8 exactly; normalization to [-1, 1] is inside the model.
    """
    return preprocess_for_training_uint8(image).astype(np.float32)
