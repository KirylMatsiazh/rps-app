import os
os.environ["KERAS_BACKEND"] = "tensorflow"
import numpy as np
import pandas as pd
import streamlit as st
from tensorflow import keras
from PIL import Image

CLASSES = ["rock", "paper", "scissors"]
PRE = {
    "VGG16": keras.applications.vgg16.preprocess_input,
    "ResNet50": keras.applications.resnet50.preprocess_input,
    "MobileNetV2": keras.applications.mobilenet_v2.preprocess_input,
    "EfficientNetB0": keras.applications.efficientnet.preprocess_input,
}

@st.cache_resource
def load(name):
    return keras.models.load_model(f"models/{name}_final.keras", compile=False)

st.title("Rock-Paper-Scissors classifier")
st.caption("Lab 3: transfer learning with VGG16, ResNet50, MobileNetV2 and EfficientNetB0")
choice = st.selectbox("Model", list(PRE), index=2)
src = st.file_uploader("Upload a photo of a hand", type=["png", "jpg", "jpeg"]) or st.camera_input("...or take a photo")

if src:
    img = Image.open(src).convert("RGB")
    st.image(img, width=300)
    x = np.asarray(img.resize((224, 224), Image.BILINEAR), dtype="float32")[None]
    p = load(choice)(PRE[choice](x), training=False).numpy()[0]
    st.subheader(f"Prediction: {CLASSES[int(p.argmax())]} ({p.max():.1%})")
    st.bar_chart(pd.DataFrame({"probability": p}, index=CLASSES))