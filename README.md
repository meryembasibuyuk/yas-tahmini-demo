# Yaş Tahmini Demo

Yüz görüntüsünden yaş tahmini yapan, derin öğrenme tabanlı bir demo uygulaması. Model; fotoğraf yükleyerek veya kamera ile gerçek zamanlı olarak kullanılabilir.

## Özellikler

- Fotoğraf yükleyerek yaş tahmini (`app.py`, Streamlit arayüzü)
- Kamera ile gerçek zamanlı yaş tahmini (`kamera.py`)
- Eğitilmiş model: `model/yas_modeli.pt`
- Eğitim grafiği, yaş dağılımı ve gerçek/tahmin karşılaştırması: `grafikler/`

## Proje Yapısı

```
yas-tahmini-demo/
├── app.py              # Streamlit arayüzü
├── kamera.py           # Kamera ile gerçek zamanlı tahmin
├── yas_cekirdek.py     # Ortak model + ön işleme ayarları (tek yerden)
├── teshis.py           # Ön işleme ayarını UTKFace üzerinde doğrulama aracı
├── kirpma_testi.py     # Kendi fotoğraflarında kırpma/ön işleme denemesi
├── test_temel.py       # Kurulumun sağlam olduğunu hızlıca doğrulayan test
├── model/
│   └── yas_modeli.pt   # Eğitilmiş model
├── grafikler/
│   ├── egitim_grafigi.png
│   ├── gercek_tahmin.png
│   └── yas_dagilimi.png
├── requirements.txt
└── README.md
```

## Kurulum

```bash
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

## Kullanılan Teknolojiler

- Python
- PyTorch / torchvision (ResNet)
- OpenCV
- Streamlit
- NumPy, Pandas, scikit-learn, Matplotlib

## Sunum / kamera ipuçları

- Kişi kameraya karşıdan baksın, ışık yüzüne gelsin (pencere arkada olmasın), yüz ekranın yaklaşık yarısını doldursun.
- Gözlük, şapka ve yüzü kapatan saçtan kaçın.
- Ekranda tek sayı yerine dar bir yaş aralığı (tahmin ± 2 yıl) gösterilir. Model test hatası yaklaşık 4.7 yıldır, bu yüzden aralık gerçek yaşı her zaman içermeyebilir; genişletmek için `yas_cekirdek.py` içindeki `ARALIK_PAYI` değiştirilir.
- `kamera.py` çalışırken `s` tuşu yazısız bir kare kaydeder; `python kirpma_testi.py --yas 22` ile bu kareler üzerinde ayar denenebilir.
- Kişisel fotoğraflar `.gitignore` ile GitHub'a gönderilmez.

## Bilinen sınırlamalar

- Model UTKFace (yaklaşık 23 bin hizalanmış yüz) ile eğitildi; test hatası (MAE) yaklaşık 4.7 yıldır. 40 yaş üstünde hata daha büyüktür (yaklaşık 7 yıl).
- Webcam görüntüsü (düşük ışık, açı, düşük çözünürlük, saç/gözlük) eğitim verisinden farklıdır; tahmin birkaç yıl sapabilir.
- Gösterilen yaş aralığı gerçek yaşı her zaman içermeyebilir.
- Yüz bulucu (Haar cascade) açılı veya kısmen kapalı yüzlerde kaçırabilir; göz doğrulaması yanlış alarmları azaltır.

## Notlar

Bu proje bir demo çalışmasıdır. Tahminler yaklaşık değerlerdir ve kesin sonuç olarak kullanılmamalıdır.