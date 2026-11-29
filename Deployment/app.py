import sys
import time
from pathlib import Path
import streamlit as st
import numpy as np
from PIL import Image
import urllib.request
from urllib.error import URLError, HTTPError

# Ensure Deployment folder is on sys.path regardless of where streamlit is invoked
DEPLOYMENT_DIR = Path(__file__).resolve().parent
REPO_ROOT = DEPLOYMENT_DIR.parent
if str(DEPLOYMENT_DIR) not in sys.path:
    sys.path.insert(0, str(DEPLOYMENT_DIR))

from utils import gen_labels, preprocess, load_baseline_model

# Page configuration
st.set_page_config(page_title="Smart Waste Segregation", page_icon="♻️", layout="centered")

@st.cache_data
def get_cached_labels():
    return gen_labels()

@st.cache_resource
def get_cached_model():
    return load_baseline_model()

labels = get_cached_labels()

# Sidebar controls for model calibration and confidence handling
st.sidebar.title("Settings & Diagnostics")
st.sidebar.markdown("**Baseline CNN (Custom Sequential)**")
conf_threshold = st.sidebar.slider(
    "Confidence Warning Threshold",
    min_value=0.10,
    max_value=0.95,
    value=0.60,
    step=0.05,
    help="Flags predictions where the top softmax probability falls below this threshold."
)
st.sidebar.info(
    "ℹ️ **Note on Softmax Probabilities:**\n"
    "Softmax output reflects normalized relative scores across known categories. "
    "It is not a calibrated measure of real-world certainty and can be overconfident on out-of-distribution inputs."
)

html_temp = '''
  <div style="display: flex; flex-direction: column; align-items: center; justify-content: center; margin-top: -30px">
    <div style = "display: flex; flex-direction: row; align-items: center; justify-content: center;">
     <center><h1 style="color: #000; font-size: 50px;"><span style="color: #0e7d73">Smart </span>Garbage</h1></center>
    <img src="https://cdn-icons-png.flaticon.com/128/1345/1345823.png" style="width: 0px;">
    </div>
    <div style="margin-top: -20px">
    <img src="https://i.postimg.cc/W3Lx45QB/Waste-management-pana.png" style="width: 400px;">
    </div>  
    </div>
'''

st.markdown(html_temp, unsafe_allow_html=True)

html_subtitle = '''
    <div>
    <center><h3 style="color: #008080; margin-top: -20px">Check the type here </h3></center>
    </div>
'''
st.markdown(html_subtitle, unsafe_allow_html=True)

opt = st.selectbox(
    "How do you want to upload the image for classification?\n",
    ('Please Select', 'Upload image via link', 'Upload image from device')
)

image = None

if opt == 'Upload image from device':
    uploaded_file = st.file_uploader('Select image file', type=['jpg', 'png', 'jpeg'])
    if uploaded_file is not None:
        try:
            image = Image.open(uploaded_file)
            image.verify()  # Validate file integrity
            uploaded_file.seek(0)
            image = Image.open(uploaded_file)  # Re-open after verify
        except Exception as e:
            st.error("Error: The selected file could not be decoded as a valid image.")
            image = None

elif opt == 'Upload image via link':
    img_url = st.text_input('Enter the Image Address')
    if img_url.strip():
        try:
            req = urllib.request.Request(
                img_url.strip(),
                headers={'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64)'}
            )
            with urllib.request.urlopen(req, timeout=8) as response:
                image = Image.open(response)
                image.verify()
                with urllib.request.urlopen(req, timeout=8) as response2:
                    image = Image.open(response2)
        except (URLError, HTTPError, ValueError) as err:
            st.error("Please enter a valid, accessible Image Address!")
            image = None
        except Exception:
            st.error("Could not parse image from the provided URL.")
            image = None

if image is not None:
    st.image(image, width=320, caption='Input Image')
    if st.button('Predict'):
        with st.spinner('Classifying with baseline CNN...'):
            try:
                processed = preprocess(image)
                model = get_cached_model()
                prediction = model.predict(processed[np.newaxis, ...], verbose=0)
                probabilities = prediction[0]
                top_idx = int(np.argmax(probabilities))
                top_label = labels[top_idx]
                top_conf = float(probabilities[top_idx])

                # Main classification message
                st.info(f'Hey! The uploaded image has been classified as " **{top_label}** product " ({top_conf * 100:.2f}% confidence)')

                # Low confidence warning check
                if top_conf < conf_threshold:
                    st.warning(
                        f"⚠️ **Low-Confidence Alert ({top_conf * 100:.1f}% < {conf_threshold * 100:.0f}% threshold):** "
                        "The model is uncertain about this classification. "
                        "Please verify the object manually or try a clearer angle."
                    )

                # Class probabilities breakdown
                with st.expander("📊 View Probability Distribution", expanded=True):
                    # Sort classes by probability descending
                    sorted_indices = np.argsort(probabilities)[::-1]
                    for idx in sorted_indices:
                        class_name = labels[idx]
                        prob_val = float(probabilities[idx])
                        col1, col2 = st.columns([3, 7])
                        col1.write(f"**{class_name.capitalize()}**")
                        col2.progress(min(max(prob_val, 0.0), 1.0), text=f"{prob_val * 100:.1f}%")

            except Exception as e:
                st.error(f"Inference error: {e}")

