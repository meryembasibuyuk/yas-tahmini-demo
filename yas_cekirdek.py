"""Yaş tahmini çekirdek modülü.

app.py (fotoğraf / kamera ile çekim) ve kamera.py (canlı kamera) aynı sınıfları
kullanır. Böylece ön işleme her yerde birebir aynı olur ve iki dosyada farklı
ayar yüzünden tutarsız sonuç çıkmaz. Ayarları sadece bu dosyadan değiştir.
"""
from collections import deque

import cv2
import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from torchvision import models, transforms

# ---------------- AYARLAR (tek yerden) ----------------
MODEL_PATH = "model/yas_modeli_v3.pt"
IMG_SIZE = 224                                   # eğitimdeki Resize ile aynı olmalı
MEAN, STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]
OUTPUT_SCALE = 1.0                               # yaşı /100 ile eğittiysen 100 yaz
MAX_YAS = 116                                    # UTKFace üst sınırı
PADDING = 0.10                                # yüz kutusunun çevresine eklenen pay. UTKFace test fotoğraflarında
                                                 # (teshis.py, 46 yüz) MAE: pay 0.0 -> 5.41, 0.1 -> 4.51, 0.25 -> 4.27, 0.4 -> 4.14
MIN_YUZ = 80                                     # piksel, daha küçük yüzler yok sayılır
DEDEKTOR = "yunet"                                # yüz bulucu: "haar" (varsayılan) | "yunet" (deneysel)
YUNET_PATH = "model/face_detection_yunet_2023mar.onnx"   # OpenCV Zoo, MIT lisansı
YUNET_ESIK = 0.8                                 # YuNet güven eşiği
NETLIK_ESIK = 25.0                               # altı "bulanık" uyarısı verir
# ------------------------------------------------------


ON_ISLEME = "yok"      # kirpma_testi.py ile ölçüp en iyisini seç: yok | clahe | germe | gri_dunya | parlat


def on_isle(yuz_bgr, mod=None):
    """Kırpılmış yüze, webcam gibi soluk/karanlık görüntüleri düzeltmek için isteğe bağlı işlem."""
    mod = mod or ON_ISLEME
    if mod == "yok":
        return yuz_bgr
    if mod == "clahe":                       # yerel kontrast artırma (yalnızca parlaklık kanalında)
        l, a, b = cv2.split(cv2.cvtColor(yuz_bgr, cv2.COLOR_BGR2LAB))
        l = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(4, 4)).apply(l)
        return cv2.cvtColor(cv2.merge((l, a, b)), cv2.COLOR_LAB2BGR)
    if mod == "germe":                       # %2-%98 aralığını 0-255'e esnet
        lo, hi = np.percentile(yuz_bgr, (2, 98))
        if hi - lo < 1:
            return yuz_bgr
        return np.clip((yuz_bgr.astype(np.float32) - lo) * 255.0 / (hi - lo), 0, 255).astype(np.uint8)
    if mod == "gri_dunya":                   # renk dengesi: kanal ortalamalarını eşitle
        f = yuz_bgr.astype(np.float32)
        ort = f.reshape(-1, 3).mean(axis=0)
        return np.clip(f * (ort.mean() / np.maximum(ort, 1.0)), 0, 255).astype(np.uint8)
    if mod == "parlat":                      # gama ile karanlık tonları aç
        tablo = (255.0 * (np.arange(256) / 255.0) ** 0.7).astype(np.uint8)
        return cv2.LUT(yuz_bgr, tablo)
    raise ValueError(f"bilinmeyen ön işleme: {mod}")


ARALIK_PAYI = 4         # ekranda gösterilen aralık = tahmin ± bu kadar yıl (2 -> toplam 4 yıllık aralık)
ARALIK_PAYI_COCUK = 1    # 13 yaş altı için daha dar (model çocuklarda daha isabetli)


def yas_araligi(yas):
    """Tahminin etrafında dar bir aralık döner (tahmin ± ARALIK_PAYI).

    DİKKAT: Aralık daraldıkça gerçek yaşı içine alma ihtimali düşer. Modelin test
    hatası UTKFace'te yaklaşık 4.8, APPA-REAL'de 5.7 yıl; ±4 aralık yalnızca gerçek yaşların bir kısmını kapsar.
    Daha güvenli (ama geniş) aralık için ARALIK_PAYI'nı büyüt (ör. 4 veya 6).
    """
    pay = ARALIK_PAYI_COCUK if yas < 13 else ARALIK_PAYI
    return max(0, round(yas - pay)), min(MAX_YAS, round(yas + pay))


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

    def tahmin(self, yuz_bgr, on_isleme=None):
        """BGR (OpenCV) formatında kırpılmış yüzden yaş döndürür."""
        rgb = cv2.cvtColor(on_isle(yuz_bgr, on_isleme), cv2.COLOR_BGR2RGB)
        x = self.tfm(Image.fromarray(rgb)).unsqueeze(0)
        if self.tta:
            x = torch.cat([x, torch.flip(x, dims=[3])])  # orijinal + aynalı
        with torch.no_grad():
            out = self.net(x)
        yas = float(self._yasa_cevir(out).mean())
        return float(np.clip(yas, 0, MAX_YAS))


class YuzAlgilayici:
    """Yüzü bulur ve model için uygun şekilde (pay bırakarak) kırpar."""

    def __init__(self, padding=PADDING, min_yuz=MIN_YUZ, dedektor=DEDEKTOR):
        self.dedektor = dedektor
        self._yunet = None              # ilk kullanımda yüklenir
        self.det = cv2.CascadeClassifier(
            cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        )
        # Yanlış alarmları (masa, duvar deseni vb.) elemek için göz doğrulaması
        self.goz = [
            cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_eye.xml"),
            cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_eye_tree_eyeglasses.xml"),
        ]
        self.padding = padding
        self.min_yuz = min_yuz
        self.dogrulandi = False

    @staticmethod
    def _alan(k):
        return k[2] * k[3]

    def _gozlu_mu(self, gri, kutu):
        """Kutunun üst kısmında en az bir göz bulunuyorsa gerçek yüz sayılır."""
        x, y, w, h = kutu
        roi = gri[y:y + int(h * 0.6), x:x + w]
        asgari = max(8, w // 10)
        yuklu = [g for g in self.goz if not g.empty()]
        if not yuklu:                      # göz modeli yüklenemediyse (eksik OpenCV kurulumu) doğrulamayı atla
            return True
        return any(
            len(g.detectMultiScale(roi, 1.1, 4, minSize=(asgari, asgari))) > 0
            for g in yuklu
        )

    def _yunet_bul(self, bgr):
        if self._yunet is None:
            self._yunet = cv2.FaceDetectorYN.create(YUNET_PATH, "", (320, 320), YUNET_ESIK)
        h, w = bgr.shape[:2]
        self._yunet.setInputSize((w, h))
        _, yuzler = self._yunet.detect(bgr)
        kutular = []
        for f in (yuzler if yuzler is not None else []):
            x, y = max(int(f[0]), 0), max(int(f[1]), 0)
            kw = min(int(f[0] + f[2]), w) - x
            kh = min(int(f[1] + f[3]), h) - y
            if min(kw, kh) >= self.min_yuz:
                kutular.append((x, y, kw, kh))
        kutular.sort(key=self._alan, reverse=True)
        self.dogrulandi = bool(kutular)
        if not kutular:
            return []
        esik = 0.35 * self._alan(kutular[0])
        return [k for k in kutular if self._alan(k) >= esik]

    def bul(self, bgr):
        """Gerçek yüz kutularını (x, y, w, h) büyükten küçüğe döndürür."""
        if self.dedektor == "yunet":
            return self._yunet_bul(bgr)
        gri = cv2.equalizeHist(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY))
        ham = self.det.detectMultiScale(
            gri, 1.1, 6, minSize=(self.min_yuz, self.min_yuz)
        )
        kutular = sorted((tuple(int(v) for v in f) for f in ham), key=self._alan, reverse=True)
        self.dogrulandi = False           # son çağrıda göz doğrulaması geçen yüz var mı?
        if not kutular:
            return []
        dogrulanan = [k for k in kutular if self._gozlu_mu(gri, k)]
        if not dogrulanan:
            return kutular[:1]            # yedek: yalnızca en büyük aday; çağıran taraf dogrulandi'ya bakmalı
        self.dogrulandi = True
        # en büyük gerçek yüzün çok altında kalan küçük kutular arka plan yanlış alarmıdır
        esik = 0.35 * self._alan(dogrulanan[0])
        return [k for k in dogrulanan if self._alan(k) >= esik]

    def kirp(self, bgr, kutu):
        x, y, w, h = kutu
        px, py = int(w * self.padding), int(h * self.padding)
        x1, y1 = max(x - px, 0), max(y - py, 0)
        x2, y2 = min(x + w + px, bgr.shape[1]), min(y + h + py, bgr.shape[0])
        return bgr[y1:y2, x1:x2]

    @staticmethod
    def parlaklik(yuz_bgr):
        """Kırpılmış yüzün ortalama parlaklığı (0-255); düşükse ortam karanlıktır."""
        return float(cv2.cvtColor(yuz_bgr, cv2.COLOR_BGR2GRAY).mean())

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