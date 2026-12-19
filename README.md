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

## Notlar

Bu proje bir demo çalışmasıdır. Tahminler yaklaşık değerlerdir ve kesin sonuç olarak kullanılmamalıdır.