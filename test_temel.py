"""Hızlı doğrulama: model yükleniyor mu, çıktılar mantıklı mı?

Kullanım:  python test_temel.py
Sunumdan önce bir kez çalıştır; hepsi "OK" ise kurulum sağlamdır.
"""
import numpy as np

from yas_cekirdek import (ARALIK_PAYI, MAX_YAS, YasTahminci, YasYumusatici,
                          YuzAlgilayici, yas_araligi)


def kontrol(ad, kosul):
    print(("OK    " if kosul else "HATA  ") + ad)
    return kosul


def main():
    sonuc = []

    # 1) Yaş aralığı
    alt, ust = yas_araligi(24)
    sonuc.append(kontrol("yaş aralığı tahmini içeriyor", alt <= 24 <= ust))
    sonuc.append(kontrol("aralık sınırları 0..MAX_YAS içinde",
                         yas_araligi(0)[0] == 0 and yas_araligi(200)[1] == MAX_YAS))
    sonuc.append(kontrol(f"yetişkin aralığı genişliği = {2 * ARALIK_PAYI} yıl", ust - alt == 2 * ARALIK_PAYI))

    # 2) Yumuşatıcı
    y = YasYumusatici(5)
    for v in (20, 22, 90, 21, 23):
        son = y.ekle(v)
    sonuc.append(kontrol("yumuşatıcı uç değeri yok sayıyor (medyan)", son == 22))

    # 3) Model
    t = YasTahminci(tta=True)
    rng = np.random.default_rng(0)
    yuz = rng.integers(60, 200, (160, 140, 3), dtype=np.uint8)   # sahte "yüz"
    tahmin = t.tahmin(yuz)
    sonuc.append(kontrol(f"model çalışıyor, tahmin 0..{MAX_YAS} arası ({tahmin:.1f})", 0 <= tahmin <= MAX_YAS))
    t.tta = False
    sonuc.append(kontrol("aynı girdi aynı sonucu veriyor (deterministik)",
                         abs(t.tahmin(yuz) - t.tahmin(yuz)) < 1e-4))

    # 4) Yüz bulucu: yüzsüz görüntüde sahte yüz bulmamalı
    alg = YuzAlgilayici()
    bos = np.full((480, 640, 3), 128, np.uint8)
    sonuc.append(kontrol("düz gri görüntüde yüz bulunmuyor", alg.bul(bos) == []))
    sonuc.append(kontrol("kırpma sınırları aşmıyor", alg.kirp(bos, (600, 440, 100, 100)).shape[0] > 0))

    print("\nTÜM TESTLER GEÇTİ" if all(sonuc) else "\nBAZI TESTLER BAŞARISIZ, yukarıdaki HATA satırlarına bak")


if __name__ == "__main__":
    main()
