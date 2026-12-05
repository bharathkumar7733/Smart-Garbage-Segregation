"""Single-page Streamlit UI for the Smart Waste Segregation Assistant (7 classes, 2 bins)."""

from __future__ import annotations

import hashlib
import io

import streamlit as st
from PIL import Image, ImageOps

from src.bin_classifier import LOW_CONFIDENCE_MESSAGE, MUNICIPAL_NOTICE, SPECIAL_CARE_WARNING
from src.inference import get_classifier


def _bytes_digest(data: bytes | None) -> str | None:
    if not data:
        return None
    return hashlib.md5(data).hexdigest()


def _init_state() -> None:
    defaults = {
        "last_upload_digest": None,
        "last_camera_digest": None,
        "active_image_bytes": None,
        "active_source": None,
        "prediction_result": None,
    }
    for key, val in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = val


def _sync_active_image(upload_bytes: bytes | None, camera_bytes: bytes | None) -> None:
    """Update active image bytes only when an input widget value changes."""
    up_digest = _bytes_digest(upload_bytes)
    cam_digest = _bytes_digest(camera_bytes)
    up_changed = up_digest != st.session_state["last_upload_digest"]
    cam_changed = cam_digest != st.session_state["last_camera_digest"]

    if not up_changed and not cam_changed:
        return

    if up_changed:
        st.session_state["last_upload_digest"] = up_digest
        if upload_bytes is not None:
            st.session_state["active_image_bytes"] = upload_bytes
            st.session_state["active_source"] = "Uploaded Image"
            st.session_state["prediction_result"] = None
            return

    if cam_changed:
        st.session_state["last_camera_digest"] = cam_digest
        if camera_bytes is not None:
            st.session_state["active_image_bytes"] = camera_bytes
            st.session_state["active_source"] = "Camera Photo"
            st.session_state["prediction_result"] = None
            return

    if camera_bytes is not None:
        st.session_state["active_image_bytes"] = camera_bytes
        st.session_state["active_source"] = "Camera Photo"
    elif upload_bytes is not None:
        st.session_state["active_image_bytes"] = upload_bytes
        st.session_state["active_source"] = "Uploaded Image"
    else:
        st.session_state["active_image_bytes"] = None
        st.session_state["active_source"] = None
    st.session_state["prediction_result"] = None


def _render_result(result: dict) -> None:
    """Render clean category, confidence, 2-bin recommendation, and guidance."""
    st.divider()
    st.subheader("Segregation Result")

    pct = round(float(result["confidence"]) * 100.0, 1)
    category_display = result["category"].title()

    if not result["confident"]:
        col1, col2 = st.columns(2)
        col1.metric("Top Guess", category_display)
        col2.metric("Confidence", f"{pct:.1f}%")
        st.warning(LOW_CONFIDENCE_MESSAGE)
        st.info(f"**Action:** {result['instruction']}")
        st.caption(f"Confidence below calibrated threshold ({result['threshold'] * 100:.0f}%). No bin assigned.")
    else:
        col1, col2 = st.columns(2)
        col1.metric("Waste Category", category_display)
        col2.metric("Confidence", f"{pct:.1f}%")

        rec_bin = result["recommended_bin"]
        if result["bin_key"] == "degradable":
            st.success(f"### Recommended Bin: {rec_bin}")
        else:
            st.info(f"### Recommended Bin: {rec_bin}")

        st.markdown(f"**Disposal Instruction:** {result['instruction']}")

    probs = result.get("probabilities", {})
    if probs:
        with st.expander("View category probabilities"):
            for label, score in sorted(probs.items(), key=lambda kv: kv[1], reverse=True):
                st.progress(min(1.0, max(0.0, float(score))), text=f"{label.title()}: {score * 100:.1f}%")

    st.caption(SPECIAL_CARE_WARNING)
    st.caption(MUNICIPAL_NOTICE)


def main() -> None:
    st.set_page_config(page_title="Smart Waste Segregation Assistant", page_icon="♻️", layout="centered")
    _init_state()

    st.title("Smart Waste Segregation Assistant")
    st.write(
        "Identify an item across seven categories (**Cardboard, Food, Glass, Metal, Paper, Plastic, Trash**) "
        "and get an immediate **DEGRADABLE** or **NON-DEGRADABLE** bin recommendation."
    )

    upload_tab, camera_tab = st.tabs(["Upload Image", "Take Photo (Camera)"])
    with upload_tab:
        uploaded = st.file_uploader(
            "Upload a waste item image",
            type=["jpg", "jpeg", "png", "webp", "bmp"],
            key="waste_file_uploader",
        )
    with camera_tab:
        captured = st.camera_input("Capture a waste item photo", key="waste_camera_input")

    upload_bytes = uploaded.getvalue() if uploaded is not None else None
    camera_bytes = captured.getvalue() if captured is not None else None
    _sync_active_image(upload_bytes, camera_bytes)

    active_bytes = st.session_state["active_image_bytes"]
    if active_bytes is None:
        st.info("Upload an image or take a camera photo above to start.")
        st.caption(SPECIAL_CARE_WARNING)
        st.caption(MUNICIPAL_NOTICE)
        return

    try:
        with Image.open(io.BytesIO(active_bytes)) as img:
            preview = ImageOps.exif_transpose(img).convert("RGB")
        st.image(preview, caption=st.session_state["active_source"], width=360)
    except Exception as exc:
        st.error(f"Could not read the selected image: {exc}")
        return

    if st.button("Classify Waste", type="primary", use_container_width=True, key="classify_waste_btn"):
        try:
            with st.spinner("Analyzing item..."):
                classifier = get_classifier()
                st.session_state["prediction_result"] = classifier.predict_bytes(active_bytes)
        except Exception as exc:
            st.error(f"Classification failed: {exc}")
            return

    if st.session_state["prediction_result"] is not None:
        _render_result(st.session_state["prediction_result"])


if __name__ == "__main__":
    main()
