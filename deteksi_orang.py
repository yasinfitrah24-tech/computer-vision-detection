import cv2
import mediapipe as mp

mp_pose = mp.solutions.pose
mp_gambar = mp.solutions.drawing_utils
pose = mp_pose.Pose(static_image_mode=True, min_detection_confidence=0.5)

gambar = cv2.imread("saul3.jpg")
gambar = cv2.resize(gambar, (500, 600))    # ← TAMBAH: kecilin biar muat layar

rgb = cv2.cvtColor(gambar, cv2.COLOR_BGR2RGB)
hasil = pose.process(rgb)

if hasil.pose_landmarks:
    mp_gambar.draw_landmarks(gambar, hasil.pose_landmarks, mp_pose.POSE_CONNECTIONS)
    print("MediaPipe: orang TERDETEKSI")
else:
    print("MediaPipe: tidak terdeteksi")

cv2.imshow("MediaPipe Pose - Saul", gambar)
cv2.waitKey(0)
cv2.destroyAllWindows()
