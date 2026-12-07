"""Streamlit front end for the Plant Disease Detector.

Run with::

    streamlit run app.py
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import streamlit as st
from PIL import Image

from src.data import load_config
from src.predict import load_predictor

st.set_page_config(page_title="Plant Disease Detector", page_icon="🌿", layout="wide")


@st.cache_resource(show_spinner="Loading model...")
def get_predictor():
    return load_predictor(load_config())


def pretty_class(name: str) -> tuple[str, str]:
    """Split a PlantVillage label into (crop, condition)."""
    crop, _, disease = name.partition("___")
    return crop.replace("_", " ").strip(), disease.replace("_", " ").strip()


cfg = load_config()

st.title("🌿 Plant Disease Detector")
st.caption(
    "MobileNetV3-Small trained on PlantVillage. A demonstration project — "
    "**not agronomic advice.**"
)

with st.sidebar:
    st.header("Settings")
    threshold = st.slider(
        "Unknown threshold",
        min_value=0.0, max_value=0.99,
        value=float(cfg["evaluation"]["unknown_confidence_threshold"]), step=0.01,
        help="Below this confidence the app says UNKNOWN instead of guessing.",
    )
    show_cam = st.checkbox("Show attention map", value=True)

predictor = get_predictor()
st.caption(f"Model: {predictor.name}")
if not predictor.trained:
    st.warning("No trained model found — predictions are random. "
               "Run `python -m src.train --track a` first.")

uploaded = st.file_uploader("Upload a leaf photo", type=["jpg", "jpeg", "png", "webp"])

if uploaded is not None:
    image = Image.open(uploaded).convert("RGB")
    left, right = st.columns([1, 1])

    with left:
        st.image(image, caption="Input", use_container_width=True)

    with st.spinner("Analysing..."):
        probs = predictor.predict_proba(image)
        result = predictor.predict(image)

    with right:
        if result["confidence"] < threshold:
            st.error(f"**Unknown** — best guess {result['label']} at only "
                     f"{result['confidence']:.1%}. Not confident enough to report.")
        else:
            crop, condition = pretty_class(result["label"])
            st.success(f"**{condition}** on {crop} — {result['confidence']:.1%} confidence")

        st.subheader("Top predictions")
        for label, conf in result["top"]:
            st.progress(min(float(conf), 1.0), text=f"{label} — {conf:.1%}")

    if show_cam and predictor.trained:
        st.subheader("What is the model looking at?")
        st.caption(
            "The attribution map highlights the pixels driving the prediction. On field photos "
            "a map that lights up the background instead of the lesion is the failure "
            "mode this project sets out to measure."
        )
        overlay, _ = predictor.cam_overlay(image)
        a, b = st.columns([1, 1])
        a.image(image, caption="Original", use_container_width=True)
        b.image(overlay, caption="Attention map", use_container_width=True)
else:
    st.info("Upload a leaf photo to get a prediction.")

with st.expander("Honest limitations"):
    st.markdown(
        "• **97.7% on PlantVillage lab photos, 18.2% on real field photos** "
        "(PlantDoc, 2,578 images). The second number is the honest one.\n\n"
        "• PlantVillage images are single leaves on uniform grey backgrounds. "
        "A phone photo has clutter, lighting and occlusion the model never saw.\n\n"
        "• **The unknown threshold is not reliable on field photos.** The model "
        "is often confidently wrong there — a 93%-confidence mistake on a "
        "squash leaf is in the README. A high score is not evidence.\n\n"
        "• 38 classes across 14 crops. Anything outside those classes has no "
        "correct answer for this model to give.\n\n"
        "• This is a demonstration, **not a diagnosis**. Do not use it to decide "
        "how to treat a crop."
    )
