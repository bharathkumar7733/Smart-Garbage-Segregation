import hashlib
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

DEPLOYMENT_DIR = Path(__file__).resolve().parent
REPO_ROOT = DEPLOYMENT_DIR.parent
if str(DEPLOYMENT_DIR) not in sys.path:
    sys.path.insert(0, str(DEPLOYMENT_DIR))

import history
from disposal import UNCERTAIN_STEPS, get_guidance
from inference import (
    FALLBACK_THRESHOLD,
    discover_models,
    fetch_image_bytes,
    load_validation_threshold,
    open_image,
    preprocess_baseline,
    preprocess_mobilenet,
)
from utils import load_baseline_model

MODELS_DIR = Path(os.environ.get("WASTE_MODELS_DIR") or (REPO_ROOT / "models"))
WEIGHTS_DIR = Path(os.environ.get("WASTE_WEIGHTS_DIR") or (REPO_ROOT / "weights"))
RESULTS_DIR = Path(os.environ.get("WASTE_RESULTS_DIR") or (REPO_ROOT / "results"))
LABELS_PATH = REPO_ROOT / "Labels.txt"
EVALUATION_PATH = RESULTS_DIR / "evaluation" / "metrics.json"
AUDIT_PATH = RESULTS_DIR / "verification" / "audit_metrics.json"
LEGACY_PATH = RESULTS_DIR / "model_comparison" / "comparison_metrics.json"

st.set_page_config(page_title="Smart Waste Segregation", page_icon="♻️", layout="centered")


@st.cache_data
def load_labels():
    return [line.strip() for line in LABELS_PATH.read_text(encoding="utf-8").splitlines() if line.strip()]


@st.cache_resource(show_spinner="Loading model...")
def load_model_by_type(path_str, model_type):
    if model_type == "baseline":
        return load_baseline_model(path_str)
    import tensorflow as tf
    return tf.keras.models.load_model(path_str)


def _evaluated_model_keys():
    if not EVALUATION_PATH.exists():
        return set()
    try:
        report = json.loads(EVALUATION_PATH.read_text(encoding="utf-8"))
        return {r.get("model_key") for r in report.get("runs", []) if r.get("model_key")}
    except Exception:
        return set()


# ---------------------------------------------------------------- Classify

def get_input_image():
    """Return (image bytes, source description) or (None, None)."""
    method = st.radio("Image source", ["Upload", "Camera", "Web link"], horizontal=True)
    if method == "Upload":
        file = st.file_uploader("Select an image", type=["jpg", "jpeg", "png"])
        if file is not None:
            return file.getvalue(), file.name
    elif method == "Camera":
        photo = st.camera_input("Take a photo of one object")
        if photo is not None:
            return photo.getvalue(), "camera"
    else:
        url = st.text_input("Image address")
        clean_url = url.strip()
        if clean_url:
            cache = st.session_state.setdefault("url_cache", {})
            refresh = st.button("Refresh link")
            if refresh or clean_url not in cache:
                try:
                    cache[clean_url] = {"ok": True, "data": fetch_image_bytes(clean_url)}
                except ValueError as err:
                    cache[clean_url] = {"ok": False, "error": str(err)}
            entry = cache[clean_url]
            if entry["ok"]:
                return entry["data"], clean_url
            st.error(entry["error"])
    return None, None


def show_result(result, labels, threshold):
    probs = result["probabilities"]
    order = np.argsort(probs)[::-1]
    top, second = int(order[0]), int(order[1])
    confidence = probs[top]

    if confidence < threshold:
        st.warning(
            f"**Not sure. Please check manually.**\n\n"
            f"Best guess: {labels[top]} ({confidence:.1%}). "
            f"Next: {labels[second]} ({probs[second]:.1%})."
        )
        st.subheader("What to do")
        st.markdown("\n".join(f"- {step}" for step in UNCERTAIN_STEPS))
    else:
        st.success(f"**{labels[top].capitalize()}** ({confidence:.1%} confidence)")
        guide = get_guidance(labels[top])
        st.subheader("How to dispose of it")
        st.markdown(f"**Stream:** {guide['stream']}")
        st.markdown("\n".join(f"- {step}" for step in guide["steps"]))
        st.info(guide["caution"])
    st.caption("General guidance only. Follow your local collection rules.")

    with st.expander("Probability for each class", expanded=True):
        for i in order:
            st.progress(
                min(max(float(probs[i]), 0.0), 1.0),
                text=f"{labels[int(i)].capitalize()}: {probs[i]:.1%}",
            )


def classify_page(labels):
    st.title("♻️ Smart Waste Segregation")
    available = discover_models(MODELS_DIR, weights_dir=WEIGHTS_DIR)
    if not available:
        st.error(f"No models found in {MODELS_DIR} or {WEIGHTS_DIR}.")
        return

    model_idx = st.sidebar.selectbox(
        "Model",
        options=list(range(len(available))),
        index=0,
        format_func=lambda idx: available[idx]["name"],
    )
    selected_model = available[model_idx]
    model_key = selected_model["key"]
    model_name = selected_model["name"]

    val_thresh, val_meta = load_validation_threshold(model_key, RESULTS_DIR)
    default_threshold = val_thresh if val_thresh is not None else FALLBACK_THRESHOLD
    threshold = st.sidebar.slider(
        "Confidence warning threshold",
        0.10,
        0.95,
        float(default_threshold),
        0.05,
        key=f"threshold_{model_key}",
    )

    st.sidebar.caption(f"Checkpoint: `{selected_model['filename']}`")
    if val_thresh is not None and val_meta is not None:
        acc_val = val_meta.get("accepted_accuracy")
        cov_val = val_meta.get("coverage")
        acc_txt = "-" if acc_val is None else f"{acc_val:.1%}"
        cov_txt = "-" if cov_val is None else f"{cov_val:.1%}"
        st.sidebar.caption(
            f"Threshold source: **Validation-selected ({val_thresh:.0%})** — "
            f"val accepted accuracy: {acc_txt}, coverage: {cov_txt}."
        )
    else:
        st.sidebar.caption(
            f"Threshold source: **Uncalibrated fallback ({FALLBACK_THRESHOLD:.0%})** — "
            "not selected using validation data (no clean validation calibration exists "
            "for this checkpoint)."
        )

    evaluated_keys = _evaluated_model_keys()
    if model_key == "mobilenetv2_combined" and model_key not in evaluated_keys:
        st.sidebar.warning("Combined model has not been evaluated via `src/evaluate_models.py` yet.")

    st.sidebar.caption(
        "The model knows only six classes, so any other object is still given one of them. "
        "Softmax confidence is not calibrated certainty."
    )

    data, source = get_input_image()
    if data is None:
        return
    try:
        image = open_image(data)
    except ValueError as err:
        st.error(str(err))
        return
    st.image(image, width=320, caption="Input image")

    image_id = hashlib.sha256(data).hexdigest()
    if st.button("Classify", type="primary"):
        try:
            prep_fn = preprocess_baseline if selected_model["model_type"] == "baseline" else preprocess_mobilenet
            batch = prep_fn(image)[np.newaxis, ...]
            model = load_model_by_type(str(selected_model["path"]), selected_model["model_type"])
            probs = [float(p) for p in model.predict(batch, verbose=0)[0]]
        except Exception as err:
            st.error(f"Prediction failed: {err}")
            return
        st.session_state["result"] = {
            "model_key": model_key,
            "image_id": image_id,
            "probabilities": probs,
        }
        top = int(np.argmax(probs))
        try:
            history.add_prediction(
                source,
                labels[top],
                probs[top],
                threshold,
                model_name,
                dict(zip(labels, probs)),
            )
        except Exception as err:
            st.warning(f"The result could not be saved to history: {err}")

    result = st.session_state.get("result")
    if result and result.get("model_key") == model_key and result.get("image_id") == image_id:
        show_result(result, labels, threshold)


# ---------------------------------------------------------------- History

def history_page(labels):
    st.title("Prediction history")
    choice = st.selectbox("Category", ["All", *labels])
    rows = history.fetch_predictions(None if choice == "All" else choice)
    if not rows:
        st.info("No predictions saved yet.")
        return

    left, right = st.columns(2)
    left.metric("Predictions", len(rows))
    right.metric("Low confidence", sum(r["low_confidence"] for r in rows))

    table = pd.DataFrame(rows).drop(columns=["probabilities"])
    table["confidence"] = (table["confidence"] * 100).round(1)
    table["threshold"] = (table["threshold"] * 100).round(0)
    table["low_confidence"] = table["low_confidence"].astype(bool)
    st.dataframe(
        table.rename(columns={"confidence": "confidence (%)", "threshold": "threshold (%)"}),
        hide_index=True,
    )

    if choice == "All":
        st.bar_chart(pd.DataFrame(rows)["predicted_class"].value_counts())

    export_name = "prediction_history.csv" if choice == "All" else f"prediction_history_{choice}.csv"
    st.download_button(
        "Download CSV",
        history.to_csv(rows).encode("utf-8-sig"),
        file_name=export_name,
        mime="text/csv",
    )

    with st.expander("Delete history"):
        confirm = st.checkbox("Yes, delete every saved prediction")
        if st.button("Delete all", disabled=not confirm):
            history.clear_history()
            st.rerun()


# ---------------------------------------------------------------- Dashboard

def load_runs():
    """Return (list of evaluation runs, source note)."""
    if EVALUATION_PATH.exists():
        report = json.loads(EVALUATION_PATH.read_text(encoding="utf-8"))
        return report["runs"], f"Evaluation run on {report['generated_at']}"

    if AUDIT_PATH.exists():
        audit = json.loads(AUDIT_PATH.read_text(encoding="utf-8"))
        labels = audit["labels"]
        runs = []
        for key, display in [("baseline_cnn", "Baseline CNN"), ("mobilenetv2", "MobileNetV2 (original)")]:
            if key not in audit.get("results", {}):
                continue
            res = audit["results"][key]
            ckpt = audit["checkpoints"][key]
            runs.append({
                "model_name": display,
                "test_set": "TrashNet test",
                "n": res["sample_count"],
                "accuracy": res["accuracy"],
                "macro_precision": res["macro_precision"],
                "macro_recall": res["macro_recall"],
                "macro_f1": res["macro_f1"],
                "weighted_f1": res["weighted_f1"],
                "file_size_mb": ckpt["size_mb"],
                "latency_ms_median": res["latency"]["median_ms"],
                "confusion_matrix": res["confusion_matrix"],
                "per_class": [
                    {
                        "class": cname,
                        "support": res["per_class"][cname]["support"],
                        "precision": res["per_class"][cname]["precision"],
                        "recall": res["per_class"][cname]["recall"],
                        "f1": res["per_class"][cname]["f1_score"],
                    }
                    for cname in labels
                ],
            })
        return runs, f"Verified Phase 2 audit ({audit.get('audit_timestamp', '')}). Run src/evaluate_models.py to refresh."

    if LEGACY_PATH.exists():
        report = json.loads(LEGACY_PATH.read_text(encoding="utf-8"))
        runs = []
        for key, name, prefix in [
            ("Baseline_Custom_CNN", "Baseline CNN", "cnn"),
            ("MobileNetV2_Transfer_Learning", "MobileNetV2 (original)", "mobilenet"),
        ]:
            model = report["models"][key]
            runs.append({
                "model_name": name,
                "test_set": "TrashNet test",
                "n": report["dataset"]["test_sample_count"],
                **{
                    m: model[m]
                    for m in ("accuracy", "macro_precision", "macro_recall", "macro_f1", "weighted_f1", "file_size_mb")
                },
                "latency_ms_median": model["latency_cpu_ms"]["median_latency_ms"],
                "per_class": [
                    {
                        "class": c["class"],
                        "support": c["support"],
                        "precision": c[f"{prefix}_precision"],
                        "recall": c[f"{prefix}_recall"],
                        "f1": c[f"{prefix}_f1"],
                    }
                    for c in report["per_class"]
                ],
            })
        return runs, "Saved comparison results. Run src/evaluate_models.py to refresh."
    return [], ""


def dashboard_page(labels):
    st.title("Model comparison")
    runs, note = load_runs()
    if not runs:
        st.info("No results found. Run: python src/evaluate_models.py")
        return
    st.caption(note)

    test_set = st.selectbox("Test set", list(dict.fromkeys(r["test_set"] for r in runs)))
    selected = [r for r in runs if r["test_set"] == test_set]
    st.caption(f"{selected[0]['n']} images. Compare models only within the same test set.")

    summary = pd.DataFrame([
        {
            "Model": r["model_name"],
            "Accuracy (%)": round(r["accuracy"] * 100, 2),
            "Macro F1 (%)": round(r["macro_f1"] * 100, 2),
            "Weighted F1 (%)": round(r["weighted_f1"] * 100, 2),
            "Median latency (ms)": r["latency_ms_median"],
            "Size (MB)": r["file_size_mb"],
        }
        for r in selected
    ])
    st.dataframe(summary, hide_index=True)

    for metric, title in [("f1", "F1 score"), ("recall", "Recall"), ("precision", "Precision")]:
        st.subheader(f"{title} by class")
        chart = pd.DataFrame({r["model_name"]: {c["class"]: c[metric] for c in r["per_class"]} for r in selected})
        st.bar_chart(chart, stack=False)

    st.subheader("Details for one model")
    name = st.selectbox("Model", [r["model_name"] for r in selected])
    run = next(r for r in selected if r["model_name"] == name)

    if "confusion_matrix" in run:
        st.markdown("**Confusion matrix** (rows: true class, columns: predicted class)")
        st.dataframe(pd.DataFrame(run["confusion_matrix"], index=labels, columns=labels))
    else:
        image = RESULTS_DIR / "model_comparison" / "confusion_matrices.png"
        if image.exists():
            st.image(str(image), caption="Confusion matrices")

    if "thresholds" in run:
        st.markdown("**Effect of the confidence threshold**")
        percent = lambda v: None if v is None else round(v * 100, 1)
        st.dataframe(
            pd.DataFrame([
                {
                    "Threshold": t["threshold"],
                    "Images accepted (%)": percent(t["coverage"]),
                    "Accuracy on accepted (%)": percent(t["accepted_accuracy"]),
                    "Accuracy on flagged (%)": percent(t["flagged_accuracy"]),
                }
                for t in run["thresholds"]
            ]),
            hide_index=True,
        )


PAGES = {"Classify": classify_page, "History": history_page, "Dashboard": dashboard_page}
page = st.sidebar.radio("Page", list(PAGES))
PAGES[page](load_labels())
