import cv2
import mediapipe as mp

mp_pose = mp.solutions.pose                      # ← ganti: hands → pose
mp_gambar = mp.solutions.drawing_utils
pose = mp_pose.Pose(min_detection_confidence=0.7)  # ← ganti: Hands → Pose

kamera = cv2.VideoCapture(0)
if not kamera.isOpened():
    print("Webcam gagal dibuka!")
    exit()

while True:
    ret, frame = kamera.read()
    if not ret:
        break

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    hasil = pose.process(rgb)                     # sama: process(rgb)

    if hasil.pose_landmarks:                      # ← ganti: multi_hand_landmarks → pose_landmarks
        mp_gambar.draw_landmarks(frame, hasil.pose_landmarks, mp_pose.POSE_CONNECTIONS)
        #                                          ↑ ganti: HAND_CONNECTIONS → POSE_CONNECTIONS

    cv2.imshow("Deteksi Pose", frame)
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

kamera.release()
cv2.destroyAllWindows()