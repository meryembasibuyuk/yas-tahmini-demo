"""Teşhis: modelin eğitimiyle hangi ön işleme uyuşuyor?

Kullanım:
    python teshis.py UTKFACE_KLASORU [ORNEK_SAYISI]

UTKFACE_KLASORU: Kaggle'daki UTKFace görüntüleri (dosya adı: yas_cinsiyet_irk_tarih.jpg).
Her ön işleme varyantı için MAE yazdırır. MAE ~5 civarı çıkan varyant,
eğitimde kullanılan ön işlemedir; yas_cekirdek.py ayarlarını ona göre düzelt.
"""
import glob
import os
import random
import sys

import cv2
import numpy as np
import torch

from yas_cekirdek import YasTahminci, YuzAlgilayici

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def hazirla(bgr, boyut, renk, norm):
    img = cv2.resize(bgr, (boyut, boyut), interpolation=cv2.INTER_LINEAR)
    if renk == "RGB":
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    x = img.astype(np.float32)
    if norm == "imagenet":
        x = (x / 255.0 - IMAGENET_MEAN) / IMAGENET_STD
    elif norm == "0.5":
        x = (x / 255.0 - 0.5) / 0.5
    elif norm == "yalniz/255":
        x = x / 255.0
    # "ham 0-255": dokunma
    return torch.from_numpy(x.transpose(2, 0, 1)).float()


def tahmin_et(net, tahminci, tensorler):
    sonuc = []
    with torch.no_grad():
        for i in range(0, len(tensorler), 32):
            out = net(torch.stack(tensorler[i:i + 32]))
            sonuc.extend(tahminci._yasa_cevir(out).tolist())
    return np.array(sonuc)


def main():
    if len(sys.argv) < 2:
        print(__doc__)
        return
    klasor = sys.argv[1]
    n = int(sys.argv[2]) if len(sys.argv) > 2 else 200

    if not os.path.isdir(klasor):
        print(f"HATA: '{klasor}' diye bir klasör yok. Yolu kontrol et "
              "(Gezgin'de klasöre sağ tık > 'Yolu kopyala').")
        return
    yollar = [
        p for p in glob.glob(os.path.join(klasor, "**", "*"), recursive=True)
        if p.lower().endswith((".jpg", ".jpeg", ".png"))
        and os.path.basename(p).split("_")[0].isdigit()
    ]
    if not yollar:
        print(f"HATA: '{klasor}' içinde yaş_cinsiyet_irk_tarih.jpg biçiminde resim yok.\n"
              "UTKFace dosya adları '26_0_2_2017....jpg' gibi, yaşla başlamalı.")
        return
    random.seed(0)
    yollar = random.sample(yollar, min(n, len(yollar)))
    gercek = np.array([int(os.path.basename(p).split("_")[0]) for p in yollar], dtype=float)
    okunanlar = [(cv2.imread(p), y) for p, y in zip(yollar, gercek)]
    okunanlar = [(r, y) for r, y in okunanlar if r is not None]
    if not okunanlar:
        print("HATA: Resimler okunamadı (dosya bozuk ya da yol Türkçe karakter içeriyor olabilir).")
        return
    resimler = [r for r, _ in okunanlar]
    gercek = np.array([y for _, y in okunanlar], dtype=float)
    print(f"{len(resimler)} görüntü, ortalama gerçek yaş: {gercek.mean():.1f}\n")

    tahminci = YasTahminci(tta=False)
    net = tahminci.net

    sonuclar = []
    for boyut in (224, 200, 128):
        for renk in ("RGB", "BGR"):
            for norm in ("imagenet", "yalniz/255", "0.5", "ham 0-255"):
                t = [hazirla(r, boyut, renk, norm) for r in resimler]
                p = tahmin_et(net, tahminci, t)
                for olcek in (1, 100):
                    mae = float(np.mean(np.abs(np.clip(p * olcek, 0, 116) - gercek)))
                    sonuclar.append((mae, boyut, renk, norm, olcek, float((p * olcek).mean())))

    sonuclar.sort()
    print("EN İYİ 8 VARYANT (MAE düşük = eğitimle uyumlu)")
    print(f"{'MAE':>6} {'boyut':>6} {'renk':>5} {'norm':>11} {'olcek':>6} {'ort.tahmin':>11}")
    for mae, b, r, nm, o, ort in sonuclar[:8]:
        print(f"{mae:6.2f} {b:6d} {r:>5} {nm:>11} {o:6d} {ort:11.1f}")

    # Aşama 2: yüz bulucu + pay (padding) etkisi, en iyi varyantla
    _, b, r, nm, o, _ = sonuclar[0]
    print(f"\nAşama 2: Haar yüz kırpma + pay etkisi (varyant: {b}, {r}, {nm}, x{o})")
    for pay in (0.0, 0.1, 0.25, 0.4):
        alg = YuzAlgilayici(padding=pay)
        t, g = [], []
        for img, y in zip(resimler, gercek):
            kutular = alg.bul(img)
            if not kutular:
                continue
            kutu = max(kutular, key=lambda k: k[2] * k[3])
            yuz = alg.kirp(img, kutu)
            if yuz.size:
                t.append(hazirla(yuz, b, r, nm))
                g.append(y)
        if t:
            p = tahmin_et(net, tahminci, t) * o
            mae = float(np.mean(np.abs(np.clip(p, 0, 116) - np.array(g))))
            print(f"  pay={pay:.2f}  yüz bulunan: {len(t)}/{len(resimler)}  MAE={mae:.2f}")
        else:
            print(f"  pay={pay:.2f}  hiç yüz bulunamadı")


if __name__ == "__main__":
    main()
