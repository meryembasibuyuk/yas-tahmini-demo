"""Canlı kamera ile yaş tahmini.

Ön işleme ve model ayarları app.py ile AYNI olsun diye hepsi yas_cekirdek.py'den
gelir. Ayarları (padding, boyut, normalizasyon vb.) sadece orada değiştir.
"""
import time

import cv2

from yas_cekirdek import YasTahminci, YasYumusatici, YuzAlgilayici

PREDICT_EVERY = 3      # her 3 karede bir tahmin (CPU'yu rahatlatır)
SMOOTH_WINDOW = 15     # tahmin dalgalanmasını azaltmak için son N tahminin medyanı


def main():
    tahminci = YasTahminci(tta=False)   # canlıda hız için aynalı doğrulama kapalı
    algilayici = YuzAlgilayici()
    yumusatici = YasYumusatici(SMOOTH_WINDOW)

    cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
    if not cap.isOpened():
        cap = cv2.VideoCapture(1, cv2.CAP_DSHOW)
    if not cap.isOpened():
        print("Kamera açılamadı. Başka bir program kamerayı kullanıyor olabilir.")
        return

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 960)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 540)

    shown_age = None
    frame_no = 0
    prev_t = time.time()
    fps = 0.0

    print("Çıkmak için pencerede 'q' tuşuna bas.")
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frame = cv2.flip(frame, 1)  # ayna görüntüsü

        kutular = algilayici.bul(frame)
        if not kutular or not algilayici.dogrulandi:   # canlıda göz doğrulamasız aday yok sayılır
            yumusatici.sifirla()
            shown_age = None
        else:
            # en büyük yüzü al (kameraya en yakın kişi)
            kutu = max(kutular, key=lambda k: k[2] * k[3])
            x, y, w, h = kutu
            yuz = algilayici.kirp(frame, kutu)

            if frame_no % PREDICT_EVERY == 0 and yuz.size > 0:
                shown_age = yumusatici.ekle(tahminci.tahmin(yuz))

            cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
            if shown_age is not None:
                label = f"Tahmini yas: {shown_age:.0f}"
                cv2.rectangle(frame, (x, max(y - 38, 0)), (x + w, y), (0, 255, 0), -1)
                cv2.putText(frame, label, (x + 6, max(y - 10, 20)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 2)

        frame_no += 1
        now = time.time()
        fps = 0.9 * fps + 0.1 * (1.0 / max(now - prev_t, 1e-6))
        prev_t = now
        cv2.putText(frame, f"FPS: {fps:.0f}  |  q: cikis", (10, 25),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

        cv2.imshow("Yas Tahmini - Canli", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
