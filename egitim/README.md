# Eğitim kodu

| Dosya | Veri | Ürettiği model |
|---|---|---|
| `yas_egitim_v1.ipynb` | UTKFace | `yas_modeli.pt` (test MAE 4.69) |
| `yas_egitim_v3_dengeli.ipynb` | UTKFace + APPA-REAL, ağırlıklı örnekleme | `yas_modeli_v3.pt` (uygulamada kullanılan) |

Notebook'lar Google Colab'da GPU ile çalıştırılır.
v3 için `veri/appa_real` klasörü `appa_real.zip` adıyla Google Drive'ın ana dizinine yüklenmelidir.

## Kırpma payı

Uygulamada yüz kutusunun çevresine eklenen pay `yas_cekirdek.py` içindeki `PADDING = 0.10` ayarıdır.
Eğitim notebook'larında ayrıca bir yüz kırpma adımı yoktur; görüntüler veri setindeki haliyle kullanılır.
