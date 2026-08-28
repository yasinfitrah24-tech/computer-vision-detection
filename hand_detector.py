import cv2
import mediapipe as mp

class HandDetector:
    def __init__(self, max_hands=2, min_confidence=0.7):
        self.mp_hands = mp.solutions.hands
        self.mp_draw = mp.solutions.drawing_utils
        self.hands = self.mp_hands.Hands(
            max_num_hands=max_hands, min_detection_confidence=min_confidence)
        self.hasil = None

    def detect(self, frame):
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        self.hasil = self.hands.process(rgb)
        return self.hasil.multi_hand_landmarks is not None   # ← beda dari pose!

    def draw(self, frame):
        if self.hasil.multi_hand_landmarks:
            for lm in self.hasil.multi_hand_landmarks:       # ← tangan pakai for!
                self.mp_draw.draw_landmarks(
                    frame, lm, self.mp_hands.HAND_CONNECTIONS)
        return frame

    def bounding_box(self, frame):
        if not self.hasil.multi_hand_landmarks:
            return None
        tinggi, lebar, _ = frame.shape
        xs, ys = [], []
        for lm in self.hasil.multi_hand_landmarks:      # kumpulin dari SEMUA tangan
            for titik in lm.landmark:
                xs.append(titik.x * lebar)
                ys.append(titik.y * tinggi)
        return int(min(xs)), int(min(ys)), int(max(xs)), int(max(ys))
    def kotak_framing(self, frame):
        if not self.hasil.multi_hand_landmarks:
            return None
        if len(self.hasil.multi_hand_landmarks) < 2:
            return None
        tinggi, lebar, _ = frame.shape
        xs, ys = [], []
        for lm in self.hasil.multi_hand_landmarks:
            for i in [4, 8]:                      # jempol(4) + telunjuk(8) tiap tangan
                titik = lm.landmark[i]
                xs.append(int(titik.x * lebar))
                ys.append(int(titik.y * tinggi))
        return min(xs), min(ys), max(xs), max(ys)   # kotak mbungkus 4 titik

    def jari_terangkat(self):
        # balikin dict: jari mana yang terangkat (True/False)
        # dibaca dari tangan PERTAMA aja (biar simpel dulu)
        if self.hasil is None or not self.hasil.multi_hand_landmarks:
            return None

        lm = self.hasil.multi_hand_landmarks[0].landmark   # tangan pertama

        # jari terangkat = ujung (tip) lebih ATAS dari sendi (y tip < y sendi)
        return {
            "telunjuk":   lm[8].y  < lm[6].y,
            "tengah":     lm[12].y < lm[10].y,
            "manis":      lm[16].y < lm[14].y,
            "kelingking": lm[20].y < lm[18].y,
        }

    def titik(self, frame, idx, tangan=0):
        if self.hasil is None or not self.hasil.multi_hand_landmarks:
            return None
        if tangan >= len(self.hasil.multi_hand_landmarks):   # tangan itu ada nggak?
            return None
        tinggi, lebar, _ = frame.shape
        lm = self.hasil.multi_hand_landmarks[tangan].landmark   # ← tangan pilihan
        return int(lm[idx].x * lebar), int(lm[idx].y * tinggi)
    def jari_terangkat(self, tangan=0):
        if self.hasil is None or not self.hasil.multi_hand_landmarks:
            return None
        if tangan >= len(self.hasil.multi_hand_landmarks):
            return None
        lm = self.hasil.multi_hand_landmarks[tangan].landmark
        return {
            "telunjuk":   lm[8].y  < lm[6].y,
            "tengah":     lm[12].y < lm[10].y,
            "manis":      lm[16].y < lm[14].y,
            "kelingking": lm[20].y < lm[18].y,
        }    