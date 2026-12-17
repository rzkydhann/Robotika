import os
import time
import urllib.request
import cv2
import serial as s
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

port = "COM5"
baudrate = 115200

try:
    ser = s.Serial(port, baudrate, timeout=1)
    print(f"Terhubung ke {port} pada {baudrate} baudrate.")
except Exception as e:
    print(f"Gagal membuka port {port}: {e}")
    exit()

# Unduh model HandLandmarker otomatis jika belum ada
MODEL_PATH = "hand_landmarker.task"
MODEL_URL = "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"
if not os.path.exists(MODEL_PATH):
    print(f"Mengunduh model {MODEL_PATH}...")
    urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)

base_options = python.BaseOptions(model_asset_path=MODEL_PATH)
options = vision.HandLandmarkerOptions(
    base_options=base_options,
    running_mode=vision.RunningMode.VIDEO,
    num_hands=1,
    min_hand_detection_confidence=0.75,
    min_tracking_confidence=0.75
)
detector = vision.HandLandmarker.create_from_options(options)

HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20), (0, 17)
]

cap = cv2.VideoCapture(0)
cap.set(3, 640)
cap.set(4, 480)

tip_ids = [8, 12, 16, 20]
last_cmd = None
last_ts = 0

while True:
    success, img = cap.read()
    if not success:
        break

    img = cv2.flip(img, 1)
    h, w, _ = img.shape
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=img_rgb)

    last_ts = max(last_ts + 1, int(time.time() * 1000))
    results = detector.detect_for_video(mp_image, last_ts)

    cmd = b'0'
    status_text = "STOP (Tangan tidak terdeteksi)"

    if results.hand_landmarks:
        landmarks = results.hand_landmarks[0]
        lm_list = [(i, int(lm.x * w), int(lm.y * h)) for i, lm in enumerate(landmarks)]

        for start_idx, end_idx in HAND_CONNECTIONS:
            cv2.line(img, (lm_list[start_idx][1], lm_list[start_idx][2]),
                     (lm_list[end_idx][1], lm_list[end_idx][2]), (0, 255, 0), 2)
        for _, cx, cy in lm_list:
            cv2.circle(img, (cx, cy), 4, (255, 0, 255), -1)

        fingers_up = 0
        for tip in tip_ids:
            if lm_list[tip][2] < lm_list[tip - 2][2]:
                fingers_up += 1

        if fingers_up == 0:
            cmd = b'0'
            status_text = "0 Jari -> STOP (0)"
        elif fingers_up == 1:
            cmd = b'1'
            status_text = "1 Jari -> MAJU (1)"
        elif fingers_up == 2:
            cmd = b'2'
            status_text = "2 Jari -> BELOK KIRI (2)"
        elif fingers_up == 3:
            cmd = b'3'
            status_text = "3 Jari -> BELOK KANAN (3)"
        elif fingers_up >= 4:
            cmd = b'4'
            status_text = "4 Jari -> MUNDUR (4)"

    if cmd != last_cmd:
        ser.write(cmd)
        last_cmd = cmd
        print(f"Kirim: {cmd.decode()} | {status_text}")

    cv2.putText(img, status_text, (20, 45), cv2.FONT_HERSHEY_SIMPLEX, 0.85, (0, 255, 0), 2)
    cv2.imshow("Ayala - Kontrol Jari (HandLandmarker)", img)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        ser.write(b'0')
        break

detector.close()
cap.release()
cv2.destroyAllWindows()
ser.close()