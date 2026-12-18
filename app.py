import cv2
import numpy as np
import streamlit as st
import torch
import torch.nn as nn
from PIL import Image
from torchvision import models, transforms

MODEL_PATH = "model/yas_modeli.pt"
IMG_SIZE = 224                                   # notebook'taki Resize ile aynı olmalı
MEAN, STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]
OUTPUT_SCALE = 1.0                               # yaşı /100 ile eğittiysen 100 yaz

st.set_page_config(page_title="Yaş Tahmini", layout="wide")


@st.cache_resource
def load_model():
    sd = torch.load(MODEL_PATH, map_location="cpu")
    if isinstance(sd, dict) and "state_dict" in sd:
        sd = sd["state_dict"]
    sd = {k.replace("module.", ""): v for k, v in sd.items()}

    if "layer1.0.conv3.weight" in sd:
        net = models.resnet50()
    elif any(k.startswith("layer4.2.") for k in sd):
        net = models.resnet34()
    else:
        net = models.resnet18()

    if "fc.weight" in sd:
        net.fc = nn.Linear(sd["fc.weight"].shape[1], sd["fc.weight"].shape[0])
    else:
        fc_keys = [k for k in sd if k.startswith("fc.")]
        raise RuntimeError(f"fc katmanı Sequential: {fc_keys}")

    net.load_state_dict(sd)
    net.eval()
    return net


@st.cache_resource
def load_face_detector():
    return cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")


tfm = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(MEAN, STD),
])


def predict_age(model, pil_img):
    x = tfm(pil_img).unsqueeze(0)
    with torch.no_grad():
        out = model(x)[0]
    if out.numel() == 1:
        return float(out.item()) * OUTPUT_SCALE
    return float(out.argmax().item())            # sınıflandırmaysa: sınıf = yaş


model = load_model()
detector = load_face_detector()

st.title("Yüzden Yaş Tahmini")
tab1, tab2 = st.tabs(["Demo", "Model Sonuçları"])

with tab1:
    file = st.file_uploader("Fotoğraf yükle", type=["jpg", "jpeg", "png"])
    if file:
        pil = Image.open(file).convert("RGB")
        img = np.array(pil)
        gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
        faces = detector.detectMultiScale(gray, 1.1, 5, minSize=(60, 60))

        if len(faces) == 0:
            st.warning("Yüz bulunamadı, tüm görüntü kullanılıyor.")
            faces = [(0, 0, img.shape[1], img.shape[0])]

        for (x, y, w, h) in faces:
            crop = Image.fromarray(img[y:y + h, x:x + w])
            age = predict_age(model, crop)
            cv2.rectangle(img, (x, y), (x + w, y + h), (0, 255, 0), 3)
            cv2.putText(img, f"{age:.0f}", (x, max(y - 10, 20)),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 255, 0), 3)
            st.success(f"Tahmini yaş: {age:.1f}")
        st.image(img, use_container_width=True)

with tab2:
    c1, c2, c3 = st.columns(3)
    c1.image("grafikler/yas_dagilimi.png", caption="Yaş dağılımı")
    c2.image("grafikler/egitim_grafigi.png", caption="Eğitim grafiği")
    c3.image("grafikler/gercek_tahmin.png", caption="Gerçek vs tahmin")