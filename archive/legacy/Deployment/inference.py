"""Image loading, EXIF-safe preprocessing, URL validation, and explicit model selection."""

import http.client
import io
import ipaddress
import json
import socket
import urllib.request
from pathlib import Path
from urllib.parse import urlparse

import numpy as np
from PIL import Image, ImageOps

IMG_SIZE = (224, 224)
BASELINE_IMG_SIZE = (300, 300)
MAX_IMAGE_BYTES = 10 * 1024 * 1024
FALLBACK_THRESHOLD = 0.60

# Priority order: MobileNetV2 (TrashNet + RealWaste) is the promoted default (index 0)
# with validation-selected threshold 0.50, while all models remain selectable in the UI.
MODEL_CANDIDATES = [
    ("mobilenetv2_combined", "mobilenetv2_combined.keras", "MobileNetV2 (TrashNet + RealWaste)", "mobilenet"),
    ("mobilenetv2_trashnet_v2", "mobilenetv2_trashnet_v2.keras", "MobileNetV2 (TrashNet, fixed split)", "mobilenet"),
    ("mobilenetv2_best", "mobilenetv2_best.keras", "MobileNetV2 (original)", "mobilenet"),
]


def discover_models(models_dir, weights_dir=None):
    """
    Return a list of available model descriptors on disk in priority order.
    Promotes MobileNetV2 (TrashNet + RealWaste) as the default when available
    while keeping all MobileNetV2 checkpoints and Baseline Custom CNN selectable.
    """
    models_dir = Path(models_dir)
    available = []
    for key, filename, name, model_type in MODEL_CANDIDATES:
        path = models_dir / filename
        if path.exists():
            available.append({
                "key": key,
                "filename": filename,
                "name": name,
                "path": path,
                "model_type": model_type,
            })

    if weights_dir is not None:
        baseline_path = Path(weights_dir) / "modelnew.h5"
        if baseline_path.exists():
            available.append({
                "key": "baseline_cnn",
                "filename": "modelnew.h5",
                "name": "Baseline Custom CNN (original)",
                "path": baseline_path,
                "model_type": "baseline",
            })
    return available


def find_model(models_dir):
    """Return (path, display name) of the default MobileNetV2 model."""
    for entry in discover_models(models_dir):
        return entry["path"], entry["name"]
    raise FileNotFoundError(f"No MobileNetV2 model found in {models_dir}")


def load_validation_threshold(model_key, results_dir):
    """
    Load the validation-selected confidence threshold for a model if saved in
    results/training_history_<model_key>.json. Never reads test-set results.
    Returns (threshold_float, metadata_dict) or (None, None).
    """
    history_path = Path(results_dir) / f"training_history_{model_key}.json"
    if not history_path.exists():
        return None, None
    try:
        payload = json.loads(history_path.read_text(encoding="utf-8"))
        val_info = payload.get("validation", {})
        selected = val_info.get("selected_threshold")
        if isinstance(selected, dict) and "threshold" in selected:
            val = float(selected["threshold"])
            if 0.10 <= val <= 0.95:
                return val, selected
        if isinstance(selected, (int, float)):
            val = float(selected)
            if 0.10 <= val <= 0.95:
                return val, {"threshold": val}
    except Exception:
        return None, None
    return None, None


def open_image_path(path):
    """Open an image file from disk with consistent EXIF orientation correction."""
    with Image.open(path) as image:
        image.load()
        return ImageOps.exif_transpose(image).convert("RGB")


def open_image(data):
    """Decode image bytes, apply phone-camera rotation, and return an RGB image."""
    if len(data) > MAX_IMAGE_BYTES:
        raise ValueError("Image is larger than 10 MB.")
    try:
        image = Image.open(io.BytesIO(data))
        image.load()
        return ImageOps.exif_transpose(image).convert("RGB")
    except Exception as exc:
        raise ValueError("The file could not be read as an image.") from exc


def preprocess_mobilenet(image):
    """
    PIL image -> float32 (224, 224, 3) with values 0-255.
    Applies EXIF orientation transpose; does not divide by 255 because the
    saved MobileNetV2 model contains an internal Rescaling layer.
    """
    image = ImageOps.exif_transpose(image)
    resample = getattr(Image, "Resampling", Image).LANCZOS
    resized = image.convert("RGB").resize(IMG_SIZE, resample=resample)
    return np.array(resized, dtype=np.float32)


def preprocess_baseline(image):
    """
    PIL image -> float32 (300, 300, 3) scaled to [0.0, 1.0] for Baseline CNN.
    """
    image = ImageOps.exif_transpose(image)
    resample = getattr(Image, "Resampling", Image).LANCZOS
    resized = image.convert("RGB").resize(BASELINE_IMG_SIZE, resample=resample)
    return np.array(resized, dtype=np.float32) / 255.0


def check_public_url(url):
    """Allow only http/https addresses that resolve to public IP addresses."""
    parsed = urlparse(url)
    if parsed.scheme not in ("http", "https") or not parsed.hostname:
        raise ValueError("Enter a full http or https image address.")
    try:
        infos = socket.getaddrinfo(parsed.hostname, None)
    except (OSError, UnicodeError) as exc:
        raise ValueError("The address could not be found.") from exc
    for info in infos:
        if not ipaddress.ip_address(info[4][0].split("%")[0]).is_global:
            raise ValueError("Local and private network addresses are not allowed.")


class _CheckedRedirects(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        check_public_url(newurl)
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def fetch_image_bytes(url, timeout=8):
    url = url.strip()
    check_public_url(url)
    request = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    try:
        with urllib.request.build_opener(_CheckedRedirects).open(request, timeout=timeout) as response:
            data = response.read(MAX_IMAGE_BYTES + 1)
    except (OSError, http.client.HTTPException, ValueError) as exc:
        raise ValueError("The image address could not be opened.") from exc
    if len(data) > MAX_IMAGE_BYTES:
        raise ValueError("Image is larger than 10 MB.")
    return data
