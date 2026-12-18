import time
from collections import deque

import cv2
import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from torchvision import models, transforms

# --- app.py ile AYNI değerler olmalı ---
MODEL_PATH = "model/yas_modeli.pt"
IMG_SIZE = 224
MEAN, STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]
OUTPUT_SCALE = 1.0
# ---------------------------------------

PREDICT_EVERY = 3      # her 3 karede bir tahmin (CPU'yu rahatlatır)
SMOOTH_WINDOW = 15     # tahmin dalgalanmasını azaltmak için ortalama
PADDING = 0.0        # yüz kutusunun çevresine eklenen pay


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

    net.fc = nn.Linear(sd["fc.weight"].shape[1], sd["fc.weight"].shape[0])
    net.load_state_dict(sd)
    net.eval()
    return net


tfm = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(MEAN, STD),
])


def predict_age(model, face_bgr):
    rgb = cv2.cvtColor(face_bgr, cv2.COLOR_BGR2RGB)
    x = tfm(Image.fromarray(rgb)).unsqueeze(0)
    with torch.no_grad():
        out = model(x)[0]
    if out.numel() == 1:
        return float(out.item()) * OUTPUT_SCALE
    return float(out.argmax().item())


def main():
    model = load_model()
    detector = cv2.CascadeClassifier(
        cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
    )

    cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
    if not cap.isOpened():
        cap = cv2.VideoCapture(1, cv2.CAP_DSHOW)
    if not cap.isOpened():
        print("Kamera açılamadı. Başka bir program kamerayı kullanıyor olabilir.")
        return

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 960)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 540)

    history = deque(maxlen=SMOOTH_WINDOW)
    shown_age = None
    frame_no = 0
    prev_t = time.time()
    fps = 0.0

    print("Çıkmak için pencerede 'q' tuşuna bas.")
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frame = cv2.flip(frame, 1)  # ayna görüntüsü
        gray = cv2.equalizeHist(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY))
        faces = detector.detectMultiScale(gray, 1.1, 5, minSize=(80, 80))

        if len(faces) == 0:
            history.clear()
            shown_age = None
        else:
            # en büyük yüzü al (kameraya en yakın kişi)
            x, y, w, h = max(faces, key=lambda f: f[2] * f[3])
            px, py = int(w * PADDING), int(h * PADDING)
            x1, y1 = max(x - px, 0), max(y - py, 0)
            x2 = min(x + w + px, frame.shape[1])
            y2 = min(y + h + py, frame.shape[0])
            crop = frame[y1:y2, x1:x2]

            if frame_no % PREDICT_EVERY == 0 and crop.size > 0:
                history.append(predict_age(model, crop))
                shown_age = float(np.mean(history))

            cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
            if shown_age is not None:
                label = f"Tahmini yas: {shown_age:.0f}"
                cv2.rectangle(frame, (x, y - 38), (x + w, y), (0, 255, 0), -1)
                cv2.putText(frame, label, (x + 6, y - 10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 2)

        frame_no += 1
        now = time.time()
        fps = 0.9 * fps + 0.1 * (1.0 / max(now - prev_t, 1e-6))
        prev_t = now
        cv2.putText(frame, f"FPS: {fps:.0f}  |  q: cikis", (10, 25),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

        cv2.imshow("Yas Tahmini - Canli", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()