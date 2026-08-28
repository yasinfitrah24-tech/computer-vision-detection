import cv2
import numpy as np
from hand_detector import HandDetector

detektor = HandDetector()
kamera = cv2.VideoCapture(0)

NAMA_FILTER = ["Sepia", "Pixelate", "Edge", "Cartoon", "Thermal"]
mode = 0

def kasih_filter(roi, mode):
    if mode == 0:                                    # sepia (matriks warna)
        kernel = np.array([[0.272, 0.534, 0.131],
                           [0.349, 0.686, 0.168],
                           [0.393, 0.769, 0.189]])
        return cv2.transform(roi, kernel)
    elif mode == 1:                                  # pixelate (resize kecil→besar)
        kecil = cv2.resize(roi, (8, 8), interpolation=cv2.INTER_LINEAR)
        return cv2.resize(kecil, (roi.shape[1], roi.shape[0]),
                          interpolation=cv2.INTER_NEAREST)
    elif mode == 2:                                  # edge (Canny → sketsa)
        abu = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
        tepi = cv2.Canny(abu, 100, 200)
        return cv2.cvtColor(tepi, cv2.COLOR_GRAY2BGR)
    elif mode == 3:                                  # cartoon (bilateral)
        return cv2.bilateralFilter(roi, 15, 80, 80)
    elif mode == 4:                                  # thermal (colormap)
        abu = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
        return cv2.applyColorMap(abu, cv2.COLORMAP_JET)
    return roi
def pilih_mode(jari):
    if jari is None:
        return 0                      # nggak ada tangan → base (sepia/blur)
    if jari["telunjuk"]:
        return 1                      # pixelate
    elif jari["tengah"]:
        return 4                      # thermal
    elif jari["manis"]:
        return 2                      # edge
    elif jari["kelingking"]:
        return 3                      # cartoon
    else:
        return 0                      # cuma jempol / semua nekuk → base
    
while True:
    ret, frame = kamera.read()
    if not ret:
        break

    if detektor.detect(frame):
        detektor.draw(frame)
        jumlah = len(detektor.hasil.multi_hand_landmarks)
        tinggi, lebar, _ = frame.shape

        konfig = [
            ("telunjuk",   8,  1, (0, 255, 255)),   # pixelate
            ("tengah",     12, 4, (0, 0, 255)),     # thermal
            ("manis",      16, 2, (255, 0, 0)),     # edge
            ("kelingking", 20, 3, (0, 255, 0)),     # cartoon
        ]

        for nama, idx, mode, warna in konfig:        # ← jari DULU
            xs, ys = [], []
            for t in range(jumlah):                  # ← tangan BELAKANGAN
                jari = detektor.jari_terangkat(t)
                jempol = detektor.titik(frame, 4, t)
                if not (jari and jempol) or not jari[nama]:
                    continue
                ujung = detektor.titik(frame, idx, t)
                if not ujung:
                    continue
                xs += [jempol[0], ujung[0]]          # numpuk dari SEMUA tangan
                ys += [jempol[1], ujung[1]]

            if not xs:
                continue

            x1, y1 = max(min(xs), 0), max(min(ys), 0)
            x2, y2 = min(max(xs), lebar), min(max(ys), tinggi)
            if x2 > x1 and y2 > y1:
                roi = frame[y1:y2, x1:x2]
                difilter = kasih_filter(roi, mode)
                frame[y1:y2, x1:x2] = cv2.addWeighted(difilter, 0.6, roi, 0.4, 0)
                cv2.rectangle(frame, (x1, y1), (x2, y2), warna, 2)
    cv2.imshow("Deteksi", frame)
    key = cv2.waitKey(1) & 0xFF
    if key == ord("q"):
        break
kamera.release()
cv2.destroyAllWindows()