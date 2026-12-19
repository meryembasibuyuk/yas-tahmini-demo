"""Kırpma payı ve ön işleme testi (kendi fotoğraf/karelerinle).

Kullanım:
    python kirpma_testi.py                          # klasördeki tüm fotoğraflar
    python kirpma_testi.py kare1.png kare2.png --yas 22

Her fotoğraf için ön işleme yöntemlerini (yok, clahe, germe, gri_dunya, parlat)
ve yüz çevresi paylarını dener. --yas verirsen (gerçek yaş; tek kişinin
fotoğrafları için) sonunda en az hatalı kombinasyonları sıralar.

İpucu: kamera.py çalışırken 's' tuşu ekran yazısız temiz kare kaydeder
(kare_*.png). Bu karelerle test et.
"""
import argparse
import os

import cv2
import numpy as np
from PIL import Image, ImageOps

from yas_cekirdek import MAX_YAS, YasTahminci, YuzAlgilayici

PAYLAR = (0.0, 0.1, 0.2)
VARYANTLAR = ("yok", "clahe", "germe", "gri_dunya", "parlat")
UZANTILAR = (".jpg", ".jpeg", ".png", ".webp", ".bmp")


def yukle(yol):
    pil = ImageOps.exif_transpose(Image.open(yol)).convert("RGB")
    bgr = cv2.cvtColor(np.array(pil), cv2.COLOR_RGB2BGR)
    h, w = bgr.shape[:2]
    if max(h, w) > 1280:
        oran = 1280 / max(h, w)
        bgr = cv2.resize(bgr, (int(w * oran), int(h * oran)), interpolation=cv2.INTER_AREA)
    return bgr


def klasorden(k):
    return sorted(os.path.join(k, f) for f in os.listdir(k) if f.lower().endswith(UZANTILAR))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("fotolar", nargs="*",
                    help="fotoğraf dosyaları veya klasör (boşsa bu klasördeki tüm fotoğraflar)")
    ap.add_argument("--yas", type=float, default=None, help="gerçek yaş (varsa)")
    a = ap.parse_args()

    yollar = []
    for f in (a.fotolar or ["."]):
        yollar += klasorden(f) if os.path.isdir(f) else [f]

    eksik = [y for y in yollar if not os.path.isfile(y)]
    if eksik or not yollar:
        mevcut = klasorden(".")
        print("HATA: " + (f"'{eksik[0]}' diye bir dosya yok." if eksik else "Fotoğraf bulunamadı."))
        print("Bu klasörde bulunan fotoğraflar:")
        print("\n".join(f"  {m}" for m in mevcut) if mevcut else
              "  (hiç yok; fotoğrafı bu klasöre koy)")
        return
    print("Test edilecek fotoğraflar:", ", ".join(yollar))

    tahminci = YasTahminci(tta=True)
    alg = YuzAlgilayici()
    toplam = {(v, p): [] for v in VARYANTLAR for p in PAYLAR}

    for yol in yollar:
        bgr = yukle(yol)
        kutular = alg.bul(bgr)
        print(f"\n{yol}  ({bgr.shape[1]}x{bgr.shape[0]} px)")
        if not kutular:
            print("  Yüz bulunamadı; bu fotoğraf atlandı.")
            continue
        kutu = max(kutular, key=lambda k: k[2] * k[3])
        print(f"  {len(kutular)} yüz; en büyük kutu {kutu[2]}x{kutu[3]} px; "
              f"göz doğrulaması: {'geçti' if alg.dogrulandi else 'GEÇMEDİ'}")
        print(f"  {'ön işleme':10s}" + "".join(f"  pay={p:.1f}" for p in PAYLAR))
        for v in VARYANTLAR:
            satir = f"  {v:10s}"
            for p in PAYLAR:
                alg.padding = p
                yas = tahminci.tahmin(alg.kirp(bgr, kutu), on_isleme=v)
                toplam[(v, p)].append(yas)
                satir += f"  {yas:7.1f}"
            print(satir)

    if a.yas is not None:
        sira = []
        for (v, p), liste in toplam.items():
            if liste:
                sira.append((float(np.mean([abs(min(x, MAX_YAS) - a.yas) for x in liste])), v, p))
        if sira:
            print(f"\nGerçek yaş {a.yas:.0f}; ortalama mutlak hata, en iyi 6 kombinasyon:")
            for hata, v, p in sorted(sira)[:6]:
                print(f"  ön işleme={v:10s} pay={p:.1f}  hata {hata:5.1f}")
            print("\nBulduğun en iyiyi yas_cekirdek.py içinde ON_ISLEME ve PADDING olarak ayarla.")


if __name__ == "__main__":
    main()
