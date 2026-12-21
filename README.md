# Yaş Tahmini Demo

Yüz görüntüsünden yaş tahmini yapan, derin öğrenme tabanlı bir demo uygulaması. Model; fotoğraf yükleyerek veya kamera ile gerçek zamanlı olarak kullanılabilir.

## Özellikler

- Fotoğraf yükleyerek yaş tahmini (`app.py`, Streamlit arayüzü)
- Kamera ile gerçek zamanlı yaş tahmini (`kamera.py`)
- Eğitilmiş model: `model/yas_modeli_v3.pt` (v2 yedek olarak `model/yas_modeli.pt`)
- Eğitim grafiği, yaş dağılımı ve gerçek/tahmin karşılaştırması: `grafikler/`

## Proje Yapısı

```
yas-tahmini-demo/
├── app.py              # Streamlit arayüzü
├── kamera.py           # Kamera ile gerçek zamanlı tahmin
├── yas_cekirdek.py     # Ortak model + ön işleme ayarları (tek yerden)
├── teshis.py           # Ön işleme ayarını UTKFace üzerinde doğrulama aracı
├── degerlendir.py      # Kendi test setinde MAE ölçümü
├── egitim/             # Eğitim notebook'ları
├── kirpma_testi.py     # Kendi fotoğraflarında kırpma/ön işleme denemesi
├── test_temel.py       # Kurulumun sağlam olduğunu hızlıca doğrulayan test
├── model/
│   ├── face_detection_yunet_2023mar.onnx  # YuNet yüz bulucu
│   ├── yas_modeli_v3.pt  # Güncel model (UTKFace + APPA-REAL ile eğitildi)
│   └── yas_modeli.pt     # Önceki sürüm (v2), karşılaştırma için
├── grafikler/
│   ├── egitim_grafigi.png
│   ├── gercek_tahmin.png
│   └── yas_dagilimi.png
├── requirements.txt
└── README.md
```

## Kurulum

Python 3.12 veya üzeri gerekir. Model dosyaları Git LFS ile saklanır; önce Git LFS kurulu olmalıdır (https://git-lfs.com), sonra:

```bash
git lfs install
git clone https://github.com/meryembasibuyuk/yas-tahmini-demo.git
cd yas-tahmini-demo
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
```

macOS / Linux için sanal ortamı `source venv/bin/activate` komutuyla etkinleştir.

## Çalıştırma

Arayüz ile:

```bash
streamlit run app.py
```

Kamera ile:

```bash
python kamera.py
```

## Doğrulama

```bash
python test_temel.py
```
Model yükleme, yaş aralığı, yumuşatma ve yüz bulucu kontrolü yapar; hepsi `OK` olmalıdır.

## Sonuçlar

Modelin eğitim sürecini ve tahmin performansını gösteren grafikler `grafikler/` klasöründedir:

- `egitim_grafigi.png`: eğitim süreci
- `gercek_tahmin.png`: gerçek yaş ile tahmin edilen yaşın karşılaştırması
- `yas_dagilimi.png`: veri setindeki yaş dağılımı

### Kendi test setimiz
YuNet ve 0.10 kırpma payıyla 11 fotoğrafta MAE: 3.44 yaş (18-25 yaş, 5 fotoğraf: 3.60). 12 fotoğraftan birinde yüz bulunamadı. Test seti küçük olduğu için bu sonuç genel başarıyı göstermez.

### Model karşılaştırması (v2 → v3)
Test kümesi: UTKFace (2371 görüntü) ve APPA-REAL (760 görüntü). v3, iki veri setiyle birlikte eğitildi.

| 18-25 yaş | v2 MAE | v3 MAE | v2 sapma | v3 sapma |
|---|---|---|---|---|
| UTKFace | 3.25 | 3.04 | +2.77 | +2.36 |
| APPA-REAL | 4.23 | 4.11 | +2.59 | +2.06 |

Genel MAE: UTKFace 4.68 → 4.76, APPA-REAL 5.71 → 5.73 (fark küçük).
v3 genç yaşlarda (13-25) daha iyi, 26-39 yaşta biraz daha kötüdür.


## Kullanılan Teknolojiler

- Python
- PyTorch / torchvision (ResNet)
- OpenCV
- Streamlit
- NumPy, Pillow

## Sunum / kamera ipuçları

- Kişi kameraya karşıdan baksın, ışık yüzüne gelsin (pencere arkada olmasın), yüz ekranın yaklaşık yarısını doldursun.
- Gözlük, şapka ve yüzü kapatan saçtan kaçın.
- Ekranda tek sayı yerine tahmin ± 4 yıl aralığı gösterilir. Model test hatası yaklaşık 4.8 (UTKFace) ile 5.7 (APPA-REAL) yıldır, bu yüzden aralık gerçek yaşı her zaman içermeyebilir; ayarlamak için `yas_cekirdek.py` içindeki `ARALIK_PAYI` değiştirilir.
- `kamera.py` çalışırken `s` tuşu yazısız bir kare kaydeder; `python kirpma_testi.py --yas 22` ile bu kareler üzerinde ayar denenebilir.
- Kişisel fotoğraflar `.gitignore` ile GitHub'a gönderilmez.

## Bilinen sınırlamalar

- Model UTKFace ve APPA-REAL (yaklaşık 25 bin eğitim görüntüsü) ile eğitildi; test hatası (MAE) UTKFace'te 4.8, APPA-REAL'de 5.7 yıldır. 40 yaş üstünde hata daha büyüktür (APPA-REAL'de yaklaşık 7-9.5 yıl).
- Model genç yetişkinleri (18-25) ortalama 2 yıl büyük, yaşlıları küçük tahmin etme eğilimindedir.
- Webcam görüntüsü (düşük ışık, açı, düşük çözünürlük, saç/gözlük) eğitim verisinden farklıdır; tahmin birkaç yıl sapabilir.
- Gösterilen yaş aralığı gerçek yaşı her zaman içermeyebilir.
- Varsayılan yüz bulucu YuNet'tir (arayüzde kutucuk ya da `yas_cekirdek.py` içinde `DEDEKTOR` ayarı); yaş tahminine etkisi küçük bir test setiyle denendi (aşağıya bakın).
- Alternatif Haar cascade yüz bulucu açılı veya kısmen kapalı yüzlerde kaçırabilir; göz doğrulaması yanlış alarmları azaltır.

## Notlar

Bu proje bir demo çalışmasıdır. Tahminler yaklaşık değerlerdir ve kesin sonuç olarak kullanılmamalıdır.