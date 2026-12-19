"""Yaş tahmini çekirdek modülü.

app.py (fotoğraf / kamera ile çekim) ve kamera.py (canlı kamera) aynı sınıfları
kullanır. Böylece ön işleme her yerde birebir aynı olur ve iki dosyada farklı
ayar yüzünden tutarsız sonuç çıkmaz. Ayarları sadece bu dosyadan değiştir.
"""
import hashlib
import os
import urllib.request
from collections import deque

import cv2
import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from torchvision import models, transforms

# ---------------- AYARLAR (tek yerden) ----------------
MODEL_PATH = "model/yas_modeli.pt"
IMG_SIZE = 224                                   # eğitimdeki Resize ile aynı olmalı
MEAN, STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]
OUTPUT_SCALE = 1.0                               # yaşı /100 ile eğittiysen 100 yaz
MAX_YAS = 116                                    # UTKFace üst sınırı
PADDING = 0.10                              # yüz kutusunun çevresine eklenen pay
MIN_YUZ = 80                                     # piksel, daha küçük yüzler yok sayılır
NETLIK_ESIK = 25.0                               # altı "bulanık" uyarısı verir

# Yüz bulucu: "auto" = YuNet varsa onu kullan, yoksa Haar; "haar" = hep Haar
VARSAYILAN_DEDEKTOR = "auto"
YUNET_YOLU = "model/face_detection_yunet_2023mar.onnx"
YUNET_URL = ("https://github.com/opencv/opencv_zoo/raw/main/models/"
             "face_detection_yunet/face_detection_yunet_2023mar.onnx")
YUNET_SHA256 = "8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4"
YUNET_ESIK = 0.7                                 # yüz güven eşiği (düşürürsen daha çok yüz bulur)
# ------------------------------------------------------


class YasTahminci:
    """Modeli bir kez yükler; kırpılmış yüzden yaş tahmini yapar."""

    def __init__(self, model_path=MODEL_PATH, output_scale=OUTPUT_SCALE, tta=True):
        self.net = self._modeli_yukle(model_path)
        self.output_scale = output_scale
        self.tta = tta  # yatay çevirilmiş kopya ile de tahmin edip ortalamayı alır
        self.tfm = transforms.Compose([
            transforms.Resize((IMG_SIZE, IMG_SIZE)),
            transforms.ToTensor(),
            transforms.Normalize(MEAN, STD),
        ])

    @staticmethod
    def _modeli_yukle(path):
        sd = torch.load(path, map_location="cpu")
        if isinstance(sd, dict) and "state_dict" in sd:
            sd = sd["state_dict"]
        sd = {k.replace("module.", ""): v for k, v in sd.items()}

        if "layer1.0.conv3.weight" in sd:
            net = models.resnet50()
        elif any(k.startswith("layer4.2.") for k in sd):
            net = models.resnet34()
        else:
            net = models.resnet18()

        if "fc.weight" not in sd:
            fc_keys = [k for k in sd if k.startswith("fc.")]
            raise RuntimeError(
                f"fc katmanı beklenen yapıda değil: {fc_keys}. "
                "Eğitimdeki fc tanımına göre _modeli_yukle fonksiyonunu uyarlamak gerekir."
            )
        net.fc = nn.Linear(sd["fc.weight"].shape[1], sd["fc.weight"].shape[0])
        net.load_state_dict(sd)
        net.eval()
        return net

    def _yasa_cevir(self, out):
        """Model çıktısını (B, C) yaş değerlerine çevirir."""
        if out.shape[1] == 1:                      # regresyon: tek sayı = yaş
            return out[:, 0].numpy() * self.output_scale
        if out.shape[1] >= 90:                     # 0..N yaş sınıfları: beklenen değer
            p = torch.softmax(out, dim=1)
            yaslar = torch.arange(out.shape[1], dtype=p.dtype)
            return (p * yaslar).sum(dim=1).numpy()
        return out.argmax(dim=1).numpy().astype(float)  # az sınıf: sınıf = yaş

    def tahmin(self, yuz_bgr):
        """BGR (OpenCV) formatında kırpılmış yüzden yaş döndürür."""
        rgb = cv2.cvtColor(yuz_bgr, cv2.COLOR_BGR2RGB)
        x = self.tfm(Image.fromarray(rgb)).unsqueeze(0)
        if self.tta:
            x = torch.cat([x, torch.flip(x, dims=[3])])  # orijinal + aynalı
        with torch.no_grad():
            out = self.net(x)
        yas = float(self._yasa_cevir(out).mean())
        return float(np.clip(yas, 0, MAX_YAS))


def yunet_indir(yol=YUNET_YOLU):
    """YuNet model dosyasını (~230 KB) indirir ve SHA-256 ile doğrular. Başarılıysa True."""
    gecici = yol + ".indiriliyor"
    try:
        os.makedirs(os.path.dirname(yol) or ".", exist_ok=True)
        urllib.request.urlretrieve(YUNET_URL, gecici)
        with open(gecici, "rb") as f:
            ozet = hashlib.sha256(f.read()).hexdigest()
        if ozet != YUNET_SHA256:
            os.remove(gecici)
            return False
        os.replace(gecici, yol)
        return True
    except Exception:
        if os.path.exists(gecici):
            os.remove(gecici)
        return False


class YuzAlgilayici:
    """Yüzü bulur ve model için uygun şekilde (pay bırakarak) kırpar.

    dedektor: "auto" (YuNet varsa YuNet, yoksa Haar), "yunet" (yoksa hata verir), "haar".
    """

    def __init__(self, padding=PADDING, min_yuz=MIN_YUZ, dedektor=VARSAYILAN_DEDEKTOR):
        self.padding = padding
        self.min_yuz = min_yuz
        self.haar = cv2.CascadeClassifier(
            cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        )
        self.yunet = None
        if dedektor in ("auto", "yunet"):
            self.yunet = self._yunet_hazirla()
            if self.yunet is None:
                if dedektor == "yunet":
                    raise RuntimeError("YuNet yüklenemedi (model dosyası indirilemedi?).")
                print("Uyarı: YuNet yüklenemedi, Haar yüz bulucu kullanılıyor.")
        self.dedektor_adi = "YuNet" if self.yunet is not None else "Haar"

    @staticmethod
    def _yunet_hazirla():
        if not hasattr(cv2, "FaceDetectorYN"):
            return None
        if not os.path.exists(YUNET_YOLU) and not yunet_indir():
            return None
        try:
            return cv2.FaceDetectorYN.create(YUNET_YOLU, "", (320, 320), YUNET_ESIK, 0.3, 5000)
        except cv2.error:
            return None

    def bul(self, bgr):
        if self.yunet is not None:
            try:
                return self._bul_yunet(bgr)
            except cv2.error:
                print("Uyarı: YuNet çalışmadı, Haar yüz bulucuya dönüldü.")
                self.yunet = None
                self.dedektor_adi = "Haar"
        return self._bul_haar(bgr)

    def _bul_yunet(self, bgr):
        h, w = bgr.shape[:2]
        self.yunet.setInputSize((w, h))
        _, yuzler = self.yunet.detect(bgr)
        if yuzler is None:
            return []
        kutular = []
        for f in yuzler:
            x1, y1 = max(int(f[0]), 0), max(int(f[1]), 0)
            x2, y2 = min(int(f[0] + f[2]), w), min(int(f[1] + f[3]), h)
            kw, kh = x2 - x1, y2 - y1
            if min(kw, kh) >= self.min_yuz:
                kutular.append((x1, y1, kw, kh))
        return kutular

    def _bul_haar(self, bgr):
        gri = cv2.equalizeHist(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY))
        yuzler = self.haar.detectMultiScale(
            gri, 1.1, 5, minSize=(self.min_yuz, self.min_yuz)
        )
        return [tuple(int(v) for v in f) for f in yuzler]

    def kirp(self, bgr, kutu):
        x, y, w, h = kutu
        px, py = int(w * self.padding), int(h * self.padding)
        x1, y1 = max(x - px, 0), max(y - py, 0)
        x2, y2 = min(x + w + px, bgr.shape[1]), min(y + h + py, bgr.shape[0])
        return bgr[y1:y2, x1:x2]

    @staticmethod
    def netlik(yuz_bgr):
        """Laplacian varyansı: düşükse görüntü bulanıktır."""
        gri = cv2.cvtColor(yuz_bgr, cv2.COLOR_BGR2GRAY)
        gri = cv2.resize(gri, (112, 112))
        return float(cv2.Laplacian(gri, cv2.CV_64F).var())


class YasYumusatici:
    """Son N tahminin medyanını alır; canlı kamerada yaşın zıplamasını azaltır."""

    def __init__(self, pencere=15):
        self.gecmis = deque(maxlen=pencere)

    def ekle(self, yas):
        self.gecmis.append(yas)
        return float(np.median(self.gecmis))

    def sifirla(self):
        self.gecmis.clear()
