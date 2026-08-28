import cv2
import mediapipe as mp

print("1. Import berhasil")

mp_tangan = mp.solutions.hands
mp_gambar = mp.solutions.drawing_utils
tangan = mp_tangan.Hands(max_num_hands=2, min_detection_confidence=0.7)
print("2. MediaPipe siap")

kamera = cv2.VideoCapture(0)
print(f"3. Kamera dibuat, isOpened: {kamera.isOpened()}")

if not kamera.isOpened():
    print("Webcam gagal dibuka!")
    exit()

print("4. Masuk loop...")
while True:
    ret, frame = kamera.read()
    if not ret:
        print("5. Gagal baca frame (ret=False)")
        break

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    hasil = tangan.process(rgb)

    if hasil.multi_hand_landmarks:
        for tangan_landmark in hasil.multi_hand_landmarks:
            mp_gambar.draw_landmarks(frame, tangan_landmark, mp_tangan.HAND_CONNECTIONS)

    cv2.imshow("Deteksi Tangan", frame)
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

kamera.release()
cv2.destroyAllWindows()