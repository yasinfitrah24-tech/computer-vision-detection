import cv2
import mediapipe as mp

mp_pose = mp.solutions.pose
mp_gambar = mp.solutions.drawing_utils
pose = mp_pose.Pose(min_detection_confidence=0.7)

kamera = cv2.VideoCapture(0)
if not kamera.isOpened():
    print("Webcam gagal dibuka!")
    exit()

while True:
    ret, frame = kamera.read()
    if not ret:
        break

    tinggi, lebar, _ = frame.shape          # ukuran frame (buat konversi koordinat)
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    hasil = pose.process(rgb)

    if hasil.pose_landmarks:
        # gambar kerangka (kayak kemarin)
        mp_gambar.draw_landmarks(frame, hasil.pose_landmarks, mp_pose.POSE_CONNECTIONS)

        # kumpulkan semua koordinat x dan y dari 33 titik
        x_list = [lm.x * lebar for lm in hasil.pose_landmarks.landmark]
        y_list = [lm.y * tinggi for lm in hasil.pose_landmarks.landmark]

        # bounding box = min & max (kayak boundingRect #42!)
        x_min, x_max = int(min(x_list)), int(max(x_list))
        y_min, y_max = int(min(y_list)), int(max(y_list))

        cv2.rectangle(frame, (x_min, y_min), (x_max, y_max), (0, 255, 0), 2)
        cv2.putText(frame, "Orang: 1", (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

    cv2.imshow("Pose + Bounding Box", frame)
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

kamera.release()
cv2.destroyAllWindows()