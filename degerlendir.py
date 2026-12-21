"""Test seti değerlendirme: MAE, yaş grubuna göre hata, sapma ve aralık kapsama.

Kullanım:
    python degerlendir.py test_seti      # ayar yaparken baktığın set
    python degerlendir.py test_final     # SADECE en sonda bir kez bak, buna göre ayar yapma
    python degerlendir.py test_seti kisi # yalnızca adı "kisi" ile başlayan kendi fotoğrafların

Etiketler iki şekilde okunur:
  1) Klasörde labels.csv varsa (sütunlar: file_name, real_age)
  2) Yoksa dosya adı yaşla başlamalı: 22_ayse.jpg, 24-mehmet.png, 21 kendim.jpg

Her çalıştırmada sonuclar_<klasor>.csv yazılır (fotoğraf başına hata).
"""
import csv
import os
import re
import sys

import cv2
import numpy as np
from PIL import Image, ImageOps

from yas_cekirdek import YasTahminci, YuzAlgilayici, yas_araligi

UZANTILAR = (".jpg", ".jpeg", ".png", ".webp", ".bmp")
GRUPLAR = [(0, 17, "0-17"), (18, 25, "18-25"), (26, 40, "26-40"), (41, 200, "41+")]
MIN_ONERILEN = 30


def etiketleri_oku(klasor):
    """{dosya_adi: gercek_yas} döndürür."""
    etiket = {}
    csv_yolu = os.path.join(klasor, "labels.csv")
    if os.path.isfile(csv_yolu):
        with open(csv_yolu, newline="", encoding="utf-8-sig") as f:
            for satir in csv.DictReader(f):
                etiket[satir["file_name"].strip()] = float(satir["real_age"])
        return etiket
    for ad in sorted(os.listdir(klasor)):
        if not ad.lower().endswith(UZANTILAR):
            continue
        # 22_ayse.jpg / 26_1_4_2017...jpg (başta yaş)  veya  kisi08_29.jpg (sondaki sayı yaş)
        m = re.match(r"\s*(\d{1,3})\D", ad) or re.search(r"_(\d{1,3})\.[A-Za-z]+$", ad)
        if m:
            etiket[ad] = float(m.group(1))
        else:
            print(f"  ATLANDI (dosya adı yaşla başlamıyor): {ad}")
    return etiket


def yukle(yol):
    pil = ImageOps.exif_transpose(Image.open(yol)).convert("RGB")
    bgr = cv2.cvtColor(np.array(pil), cv2.COLOR_RGB2BGR)
    h, w = bgr.shape[:2]
    if max(h, w) > 1280:
        oran = 1280 / max(h, w)
        bgr = cv2.resize(bgr, (int(w * oran), int(h * oran)), interpolation=cv2.INTER_AREA)
    return bgr


def ozet(ad, gercek, tahmin):
    gercek, tahmin = np.array(gercek), np.array(tahmin)
    hata = tahmin - gercek
    kapsam = np.mean([yas_araligi(t)[0] <= g <= yas_araligi(t)[1] for g, t in zip(gercek, tahmin)])
    print(f"  {ad:8s} n={len(gercek):3d}  MAE={np.abs(hata).mean():5.2f}  "
          f"sapma={hata.mean():+5.2f}  aralık kapsama=%{100 * kapsam:3.0f}")


def main():
    if len(sys.argv) < 2 or not os.path.isdir(sys.argv[1]):
        print(__doc__)
        return
    klasor = sys.argv[1]
    etiket = etiketleri_oku(klasor)
    if len(sys.argv) > 2:                      # ör. python degerlendir.py test_seti kisi
        on_ek = sys.argv[2]
        etiket = {a: g for a, g in etiket.items() if a.startswith(on_ek)}
        print(f"Yalnızca '{on_ek}' ile başlayan {len(etiket)} dosya kullanılıyor.")
    if not etiket:
        print("HATA: etiketli fotoğraf bulunamadı.")
        return

    tahminci = YasTahminci(tta=True)
    alg = YuzAlgilayici()

    satirlar, yuzsuz = [], []
    for ad, gercek in etiket.items():
        yol = os.path.join(klasor, ad)
        if not os.path.isfile(yol):
            print(f"  ATLANDI (dosya yok): {ad}")
            continue
        bgr = yukle(yol)
        kutular = alg.bul(bgr)
        if not kutular:
            yuzsuz.append(ad)
            continue
        kutu = max(kutular, key=lambda k: k[2] * k[3])
        tahmin = tahminci.tahmin(alg.kirp(bgr, kutu))
        satirlar.append((ad, gercek, tahmin))

    if not satirlar:
        print("HATA: hiçbir fotoğrafta yüz bulunamadı.")
        return

    print(f"\n{klasor}: {len(satirlar)} fotoğraf değerlendirildi, {len(yuzsuz)} tanesinde yüz bulunamadı")
    if yuzsuz:
        print("  Yüz bulunamayanlar:", ", ".join(yuzsuz))
    if len(satirlar) < MIN_ONERILEN:
        print(f"  UYARI: {len(satirlar)} fotoğraf az; {MIN_ONERILEN}+ olmadan sonuçlar tesadüf olabilir.")

    print("\nFotoğraf başına (en büyük hatadan başlayarak):")
    print(f"  {'dosya':28s} {'gerçek':>7s} {'tahmin':>7s} {'hata':>6s}")
    for ad, g, t in sorted(satirlar, key=lambda s: -abs(s[2] - s[1])):
        print(f"  {ad[:28]:28s} {g:7.0f} {t:7.1f} {t - g:+6.1f}")

    print("\nGenel ve yaş gruplarına göre:")
    gercek = [s[1] for s in satirlar]
    tahmin = [s[2] for s in satirlar]
    ozet("TÜMÜ", gercek, tahmin)
    for alt, ust, etiket_adi in GRUPLAR:
        secili = [(g, t) for _, g, t in satirlar if alt <= g <= ust]
        if secili:
            ozet(etiket_adi, *zip(*secili))
    print("\n  sapma > 0: model fazla yaşlı tahmin ediyor, < 0: fazla genç.")

    cikti = f"sonuclar_{os.path.basename(os.path.normpath(klasor))}.csv"
    with open(cikti, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["file_name", "real_age", "pred_age", "error"])
        for ad, g, t in satirlar:
            w.writerow([ad, g, round(t, 2), round(t - g, 2)])
    print(f"\nKaydedildi: {cikti}")


if __name__ == "__main__":
    main()
