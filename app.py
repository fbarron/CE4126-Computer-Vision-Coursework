import json
from pathlib import Path

import cv2 as cv
import numpy as np
import pandas as pd
import streamlit as st
import torch
import torch.nn as nn
from torchvision import models, transforms

CONFIG_PATH = Path("models") / "app_config.json"
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


# Same pre-processing as notebook 
def crop_fundus(image_bgr, threshold=15):
    grey = image_bgr.max(axis=2)
    rows = np.where(grey.max(axis=1) > threshold)[0]
    cols = np.where(grey.max(axis=0) > threshold)[0]
    if len(rows) and len(cols):
        image_bgr = image_bgr[rows[0]:rows[-1] + 1, cols[0]:cols[-1] + 1]
    h, w = image_bgr.shape[:2]
    side = max(h, w)
    top, left = (side - h) // 2, (side - w) // 2
    return cv.copyMakeBorder(image_bgr, top, side - h - top, left, side - w - left, cv.BORDER_CONSTANT, value=0)


def apply_clahe(image_bgr):
    lab = cv.cvtColor(image_bgr, cv.COLOR_BGR2LAB)
    lab[:, :, 0] = cv.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(lab[:, :, 0])
    return cv.cvtColor(lab, cv.COLOR_LAB2BGR)


@st.cache_resource
def load_model():
    config = json.loads(CONFIG_PATH.read_text())
    n = len(config["label_columns"])
    if config["model_name"].startswith("DenseNet121"):
        model = models.densenet121(weights=None)
        model.classifier = nn.Sequential(nn.Dropout(0.3), nn.Linear(model.classifier.in_features, n))
    else:
        model = models.resnet50(weights=None)
        model.fc = nn.Sequential(nn.Dropout(0.3), nn.Linear(model.fc.in_features, n))
    model.load_state_dict(torch.load(config["weights"], map_location="cpu"))
    return model.eval(), config


def gradcam(model, image_tensor, target_index):
    layer = model.features.denseblock4 if hasattr(model, "features") else model.layer4
    store = {}

    def hook(module, inputs, output):
        store["a"] = output
        output.register_hook(lambda g: store.__setitem__("g", g))

    handle = layer.register_forward_hook(hook)
    model.zero_grad()
    model(image_tensor.unsqueeze(0).requires_grad_(True))[0, target_index].backward()
    handle.remove()
    weights = store["g"].mean(dim=(2, 3), keepdim=True)
    cam = torch.relu((weights * store["a"]).sum(dim=1)).squeeze().detach().numpy()
    cam = cv.resize(cam, (image_tensor.shape[2], image_tensor.shape[1]))
    return cam / cam.max() if cam.max() > 0 else cam


st.title("Retinal multi-disease screening")
st.caption("CM4126 coursework")

#Make sure notebook is run first.
if not CONFIG_PATH.exists():
    st.error("models/app_config.json not found. Run the notebook first.")
    st.stop()

model, config = load_model()
st.write(f"Model: **{config['model_name']}**")
upload = st.file_uploader("Upload a colour fundus image", type=["png", "jpg", "jpeg"])

if upload is not None:
    image = cv.imdecode(np.frombuffer(upload.read(), np.uint8), cv.IMREAD_COLOR)
    image = crop_fundus(image)
    if config["use_clahe"]:
        image = apply_clahe(image)
    size = config["image_size"]
    image = cv.cvtColor(cv.resize(image, (size, size), interpolation=cv.INTER_AREA), cv.COLOR_BGR2RGB)
    tensor = transforms.Compose([transforms.ToTensor(), transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD)])(image)

    with torch.no_grad():
        probabilities = torch.sigmoid(model(tensor.unsqueeze(0)))[0].numpy()
    table = pd.DataFrame({"Label": config["label_columns"], "Probability": probabilities,
                          "Threshold": config["thresholds"]})
    table["Predicted"] = table["Probability"] >= table["Threshold"]
    table = table.sort_values("Probability", ascending=False)

    risk = table.set_index("Label").loc["Disease_Risk"]
    st.metric("Disease risk (abnormal)", f"{risk['Probability']:.2f}",
              "abnormal" if risk["Predicted"] else "normal")

    choices = [l for l in table["Label"] if l != "Disease_Risk"]
    target = st.selectbox("Grad-CAM for label", choices, index=0)
    cam = gradcam(model, tensor, config["label_columns"].index(target))
    heat = cv.cvtColor(cv.applyColorMap(np.uint8(255 * cam), cv.COLORMAP_JET), cv.COLOR_BGR2RGB)
    overlay = np.uint8(0.6 * image + 0.4 * heat)

    left, right = st.columns(2)
    left.image(image, caption="Pre-processed input")
    right.image(overlay, caption=f"Grad-CAM: {target}")
    st.dataframe(table.reset_index(drop=True), use_container_width=True)
