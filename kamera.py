"""Canlı kamera ile yaş tahmini.

Ön işleme ve model ayarları app.py ile AYNI olsun diye hepsi yas_cekirdek.py'den
gelir. Ayarları (padding, boyut, normalizasyon vb.) sadece orada değiştir.

Sunum için güvenlik önlemleri: yüz çok uzaksa ya da ortam karanlıksa tahmin
gösterilmez, ilk ölçümler oturana kadar "Olculuyor..." yazar ve sonuç tek
sayı yerine olası aralık olarak verilir.
"""
import sys
import time

import cv2

from yas_cekirdek import YasTahminci, YasYumusatici, YuzAlgilayici, yas_araligi

PREDICT_EVERY = 3      # her 3 karede bir tahmin (CPU'yu rahatlatır)
SMOOTH_WINDOW = 30     # son N tahminin medyanı (uzun pencere = daha kararlı)
MIN_OLCUM = 12         # aralığı göstermeden önce gereken ölçüm sayısı (~1.5-2 sn)
KAYIP_ESIK = 20        # yüz bu kadar kare üst üste kaybolursa ölçüm sıfırlanır (tek kare titremesi sıfırlamaz)
SABIT_FARK = 3         # ekrandaki yaş merkezi, ancak medyan bu kadar yıl kayarsa güncellenir
MIN_YUZ_PX = 120       # daha küçük yüzde tahmin yapılmaz ("Yaklas")
MIN_PARLAKLIK = 50     # daha karanlık yüzde tahmin yapılmaz ("Isik az")

YESIL, SARI = (0, 255, 0), (0, 215, 255)


def main():
    tahminci = YasTahminci(tta=False)   # canlıda hız için aynalı doğrulama kapalı
    algilayici = YuzAlgilayici()
    yumusatici = YasYumusatici(SMOOTH_WINDOW)

    # DirectShow yalnızca Windows'ta var; macOS/Linux'ta otomatik seçilir
    arka_uc = cv2.CAP_DSHOW if sys.platform == "win32" else cv2.CAP_ANY
    cap = cv2.VideoCapture(0, arka_uc)
    if not cap.isOpened():
        cap = cv2.VideoCapture(1, arka_uc)
    if not cap.isOpened():
        print("Kamera açılamadı. Başka bir program kamerayı kullanıyor olabilir.")
        return

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 960)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 540)

    frame_no = 0
    prev_t = time.time()
    fps = 0.0
    shown_age = None
    kayip = 0

    print("Çıkmak için pencerede 'q' tuşuna bas.")
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frame = cv2.flip(frame, 1)  # ayna görüntüsü

        temiz = frame.copy()   # 's' tuşu için, üzerine yazı/kutu çizilmeden önceki kare
        kutular = algilayici.bul(frame)
        if not kutular or not algilayici.dogrulandi:
            # göz doğrulaması geçmeyen aday (masa vb.) yok sayılır; kısa titremeler ölçümü sıfırlamaz
            kayip += 1
            if kayip >= KAYIP_ESIK:
                yumusatici.sifirla()
                shown_age = None
        else:
            kayip = 0
            # en büyük yüzü al (kameraya en yakın kişi)
            kutu = max(kutular, key=lambda k: k[2] * k[3])
            x, y, w, h = kutu
            yuz = algilayici.kirp(frame, kutu)

            if w < MIN_YUZ_PX:
                yumusatici.sifirla()
                shown_age, mesaj, renk = None, "Yaklas", SARI
            elif yuz.size == 0 or algilayici.parlaklik(yuz) < MIN_PARLAKLIK:
                yumusatici.sifirla()
                shown_age, mesaj, renk = None, "Isik az", SARI
            else:
                if frame_no % PREDICT_EVERY == 0:
                    medyan = yumusatici.ekle(tahminci.tahmin(yuz))
                    # histerezis: küçük dalgalanmalarda ekrandaki değeri sabit tut
                    if shown_age is None or abs(medyan - shown_age) >= SABIT_FARK:
                        shown_age = medyan
                if shown_age is None or len(yumusatici.gecmis) < MIN_OLCUM:
                    mesaj, renk = "Olculuyor...", SARI
                else:
                    alt, ust = yas_araligi(shown_age)
                    mesaj, renk = f"Yas: {alt}-{ust}", YESIL

            cv2.rectangle(frame, (x, y), (x + w, y + h), renk, 2)
            cv2.rectangle(frame, (x, max(y - 38, 0)), (x + w, y), renk, -1)
            cv2.putText(frame, mesaj, (x + 6, max(y - 10, 20)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 2)

        frame_no += 1
        now = time.time()
        fps = 0.9 * fps + 0.1 * (1.0 / max(now - prev_t, 1e-6))
        prev_t = now
        cv2.putText(frame, f"FPS: {fps:.0f}  |  q: cikis  |  s: kare kaydet", (10, 25),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

        cv2.imshow("Yas Tahmini - Canli", frame)
        tus = cv2.waitKey(1) & 0xFF
        if tus == ord("q"):
            break
        if tus == ord("s"):
            ad = time.strftime("kare_%H%M%S.png")
            cv2.imwrite(ad, temiz)
            print("Kaydedildi:", ad)

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
