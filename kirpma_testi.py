"""Kendi fotoğrafınla kırpma payı testi.

Kullanım:
    python kirpma_testi.py foto1.jpg [foto2.jpg ...] [--yas 30]

Her fotoğraf için farklı yüz çevresi payları (padding) ve "tüm görüntü" ile
tahmin edilen yaşı yazar. --yas verirsen (gerçek yaş) en az hatalı ayarı gösterir.
Birden fazla fotoğraf verirsen sonunda ortalama hata hesaplanır (hepsi aynı
yaştaymış gibi değil; her biri için --yas ayrı ayrı verilemez, bu yüzden tek
kişinin fotoğraflarını kullan).
"""
import argparse
import os

import cv2
import numpy as np
from PIL import Image, ImageOps

from yas_cekirdek import MAX_YAS, YasTahminci, YuzAlgilayici

PAYLAR = (0.0, 0.1, 0.2, 0.3, 0.4, 0.5)


def yukle(yol):
    pil = ImageOps.exif_transpose(Image.open(yol)).convert("RGB")
    bgr = cv2.cvtColor(np.array(pil), cv2.COLOR_RGB2BGR)
    h, w = bgr.shape[:2]
    if max(h, w) > 1280:
        oran = 1280 / max(h, w)
        bgr = cv2.resize(bgr, (int(w * oran), int(h * oran)), interpolation=cv2.INTER_AREA)
    return bgr


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("fotolar", nargs="*",
                    help="fotoğraf dosyaları veya klasör (boşsa bu klasördeki tüm fotoğraflar)")
    ap.add_argument("--yas", type=float, default=None, help="gerçek yaş (varsa)")
    a = ap.parse_args()

    uzantilar = (".jpg", ".jpeg", ".png", ".webp", ".bmp")

    def klasorden(k):
        return sorted(os.path.join(k, f) for f in os.listdir(k) if f.lower().endswith(uzantilar))

    yollar = []
    for f in (a.fotolar or ["."]):
        yollar += klasorden(f) if os.path.isdir(f) else [f]

    eksik = [y for y in yollar if not os.path.isfile(y)]
    if eksik or not yollar:
        mevcut = klasorden(".")
        print("HATA: " + (f"'{eksik[0]}' diye bir dosya yok." if eksik else "Fotoğraf bulunamadı."))
        print("Bu klasörde bulunan fotoğraflar:")
        print("\n".join(f"  {m}" for m in mevcut) if mevcut else
              "  (hiç yok; fotoğrafı bu klasöre sürükleyip bırak)")
        return
    a.fotolar = yollar
    print("Test edilecek fotoğraflar:", ", ".join(yollar))

    tahminci = YasTahminci(tta=True)
    alg = YuzAlgilayici()
    toplam = {p: [] for p in PAYLAR}
    toplam["tum"] = []

    for yol in a.fotolar:
        bgr = yukle(yol)
        kutular = alg.bul(bgr)
        print(f"\n{yol}  ({bgr.shape[1]}x{bgr.shape[0]} px)")
        if not kutular:
            print("  Haar yüz bulamadı; yalnızca 'tüm görüntü' denenecek.")
        else:
            kutu = max(kutular, key=lambda k: k[2] * k[3])
            print(f"  {len(kutular)} yüz bulundu; en büyük kutu: {kutu[2]}x{kutu[3]} px")
            for pay in PAYLAR:
                alg.padding = pay
                yas = tahminci.tahmin(alg.kirp(bgr, kutu))
                toplam[pay].append(yas)
                print(f"  pay={pay:.1f}  -> {yas:5.1f}")
        yas = tahminci.tahmin(bgr)
        toplam["tum"].append(yas)
        print(f"  tüm görüntü -> {yas:5.1f}")

    if a.yas is not None:
        print(f"\nGerçek yaş {a.yas:.0f}; ortalama mutlak hata (düşük = iyi):")
        sira = []
        for k, v in toplam.items():
            if v:
                sira.append((float(np.mean([abs(min(x, MAX_YAS) - a.yas) for x in v])), k))
        for hata, k in sorted(sira):
            ad = "tüm görüntü" if k == "tum" else f"pay={k:.1f}"
            print(f"  {ad:12s} hata {hata:5.1f}")


if __name__ == "__main__":
    main()
