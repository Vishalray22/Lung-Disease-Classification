"""Interactive educational demo for the saved chest X-ray classifier."""

import sys
from pathlib import Path

import streamlit as st
import torch
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from config import CHECKPOINT_DIR
from utils import (
    get_device,
    inference_transform,
    load_checkpoint,
    make_gradcam,
    overlay_gradcam,
)


st.set_page_config(page_title="Lung Disease Classification", layout="centered")
st.title("Lung Disease Classification from Chest X-rays")
st.warning("Educational use only. Not a medical diagnosis.")

available_models = sorted(
    path.name.removesuffix("_best.pth")
    for path in CHECKPOINT_DIR.glob("*_best.pth")
) if CHECKPOINT_DIR.exists() else []
if not available_models:
    st.error("No trained model checkpoint found. Train a model before using this app.")
    st.stop()

model_name = st.selectbox("Choose a trained model", available_models)
uploaded_file = st.file_uploader("Upload a chest X-ray image", type=["png", "jpg", "jpeg"])
if uploaded_file is not None:
    image = Image.open(uploaded_file).convert("RGB")
    st.image(image, caption="Uploaded X-ray", use_container_width=True)

    @st.cache_resource
    def get_model(selected_name):
        device = get_device()
        loaded_model, names, _saved_checkpoint = load_checkpoint(selected_name, device)
        return loaded_model, names, device

    try:
        model, class_names, device = get_model(model_name)
        input_tensor = inference_transform()(image).unsqueeze(0).to(device)
        with torch.inference_mode():
            probabilities = torch.softmax(model(input_tensor), dim=1)[0].cpu()
        predicted_index = int(probabilities.argmax().item())
        st.subheader(f"Prediction: {class_names[predicted_index]}")
        st.write(f"Confidence: {probabilities[predicted_index].item():.1%}")
        st.bar_chart(
            {
                "Probability": {
                    name: float(probabilities[index])
                    for index, name in enumerate(class_names)
                }
            }
        )
        with torch.enable_grad():
            heatmap = make_gradcam(model, input_tensor, predicted_index)
        st.subheader("Grad-CAM visualization")
        st.image(overlay_gradcam(image, heatmap), use_container_width=True)
        st.caption(
            "Grad-CAM highlights image regions that influenced this model output; "
            "it is not a clinical explanation."
        )
    except (FileNotFoundError, ValueError, RuntimeError) as error:
        st.error(f"Could not run prediction: {error}")
