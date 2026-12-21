import os

import cv2
import numpy as np
import streamlit as st
from PIL import Image, ImageOps

from yas_cekirdek import DEDEKTOR, NETLIK_ESIK, PADDING, YasTahminci, YuzAlgilayici, yas_araligi

MAX_KENAR = 1280          # büyük telefon fotoğrafları bu boyuta küçültülür (hız)
FONT = cv2.FONT_HERSHEY_SIMPLEX

st.set_page_config(page_title="Yaş Tahmini", layout="wide")


@st.cache_resource
def tahminci_yukle():
    return YasTahminci()


@st.cache_resource
def algilayici_yukle():
    return YuzAlgilayici()


tahminci = tahminci_yukle()
algilayici = algilayici_yukle()

with st.sidebar:
    st.header("Ayarlar")
    algilayici.padding = st.slider(
        "Yüz çevresi payı", 0.0, 0.5, PADDING, 0.05,
        help="Yüz kutusunun çevresine eklenen pay. Model sıkı kırpılmış yüzlerle "
             "eğitildi; pay arttıkça tahmin genellikle gençleşir. Önerilen: 0.10.",
    )
    tahminci.tta = st.checkbox(
        "Aynalı doğrulama (daha doğru, biraz yavaş)", value=True
    )
    algilayici.dedektor = "yunet" if st.checkbox(
        "YuNet yüz bulucu (deneysel)", value=DEDEKTOR == "yunet"
    ) else "haar"
    st.caption(
        "İpucu: Işık yüzün önünden gelsin, karşıdan bak, gözlük/şapka yüzü kapatmasın."
    )


def goruntu_isle(kaynak):
    """Yüklenen veya kameradan çekilen görüntüde yüzleri bulup yaşı tahmin eder."""
    pil = ImageOps.exif_transpose(Image.open(kaynak)).convert("RGB")  # telefon döndürmesi
    bgr = cv2.cvtColor(np.array(pil), cv2.COLOR_RGB2BGR)

    h, w = bgr.shape[:2]
    if max(h, w) > MAX_KENAR:
        oran = MAX_KENAR / max(h, w)
        bgr = cv2.resize(bgr, (int(w * oran), int(h * oran)), interpolation=cv2.INTER_AREA)
        h, w = bgr.shape[:2]

    kutular = algilayici.bul(bgr)
    if not kutular:
        st.warning(
            "Yüz bulunamadı, tüm görüntü kullanılıyor; doğruluk düşebilir. "
            "Yüzün net göründüğü, karşıdan çekilmiş bir fotoğraf dene."
        )
        kutular = [(0, 0, w, h)]
    elif not algilayici.dogrulandi:
        st.warning(
            "Yüz net doğrulanamadı (gözler bulunamadı). Aday bölge kullanılıyor; "
            "yüz değilse sonuç yanlış olur. Işığı artırıp karşıdan çekmeyi dene."
        )
    elif len(kutular) > 1:
        st.info(f"{len(kutular)} yüz bulundu.")

    cizim = bgr.copy()  # kutuları kopyaya çiz; yoksa sonraki yüzün kırpımına çizgiler karışır
    for i, kutu in enumerate(sorted(kutular, key=lambda k: k[2] * k[3], reverse=True), 1):
        x, y, kw, kh = kutu
        yuz = algilayici.kirp(bgr, kutu)
        yas = tahminci.tahmin(yuz)

        cv2.rectangle(cizim, (x, y), (x + kw, y + kh), (0, 255, 0), max(2, kw // 100))
        cv2.putText(cizim, f"{yas:.0f}", (x, max(y - 10, 25)), FONT,
                    max(0.8, kw / 200), (0, 255, 0), 2)

        alt, ust = yas_araligi(yas)
        st.success(f"Yüz {i}: tahmini yaş ≈ {yas:.0f}  (olası aralık {alt}–{ust})")
        if algilayici.netlik(yuz) < NETLIK_ESIK:
            st.caption(f"Yüz {i} bulanık görünüyor, tahmin güvenilir olmayabilir.")

    st.image(cizim, channels="BGR", width="stretch")


st.title("Yüzden Yaş Tahmini")
tab1, tab2, tab3 = st.tabs(["Fotoğraf yükle", "Kamera ile çek", "Model Sonuçları"])

with tab1:
    dosya = st.file_uploader("Fotoğraf yükle", type=["jpg", "jpeg", "png"])
    if dosya:
        goruntu_isle(dosya)

with tab2:
    foto = st.camera_input("Yüzünü kadraja al ve fotoğraf çek")
    if foto:
        goruntu_isle(foto)
    st.caption("Canlı (sürekli) tahmin için terminalde: python kamera.py")

with tab3:
    c1, c2, c3 = st.columns(3)
    for kolon, yol, baslik in [
        (c1, "grafikler/yas_dagilimi.png", "Yaş dağılımı"),
        (c2, "grafikler/egitim_grafigi.png", "Eğitim grafiği"),
        (c3, "grafikler/gercek_tahmin.png", "Gerçek vs tahmin"),
    ]:
        if os.path.exists(yol):
            kolon.image(yol, caption=baslik)
        else:
            kolon.warning(f"{yol} bulunamadı")