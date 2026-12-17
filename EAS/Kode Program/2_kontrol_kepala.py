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

MODEL_PATH = "face_landmarker.task"
MODEL_URL = "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task"
if not os.path.exists(MODEL_PATH):
    print(f"Mengunduh model {MODEL_PATH}...")
    urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)

base_options = python.BaseOptions(model_asset_path=MODEL_PATH)
options = vision.FaceLandmarkerOptions(
    base_options=base_options,
    running_mode=vision.RunningMode.VIDEO,
    num_faces=1,
    min_face_detection_confidence=0.7,
    min_tracking_confidence=0.7
)
detector = vision.FaceLandmarker.create_from_options(options)

cap = cv2.VideoCapture(0)
cap.set(3, 640)
cap.set(4, 480)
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
    status_text = "STOP (Wajah tidak terdeteksi)"

    if results.face_landmarks:
        lm = results.face_landmarks[0]

        nose_x, nose_y = lm[1].x, lm[1].y
        left_x, right_x = lm[234].x, lm[454].x
        top_y, bottom_y = lm[10].y, lm[152].y

        ratio_x = (nose_x - left_x) / max((right_x - left_x), 0.001)
        ratio_y = (nose_y - top_y) / max((bottom_y - top_y), 0.001)

        cv2.circle(img, (int(nose_x * w), int(nose_y * h)), 6, (0, 0, 255), -1)

        if ratio_x < 0.35:
            cmd = b'2'
            status_text = "Toleh Kiri -> BELOK KIRI (2)"
        elif ratio_x > 0.65:
            cmd = b'3'
            status_text = "Toleh Kanan -> BELOK KANAN (3)"
        elif ratio_y < 0.48:
            cmd = b'1'
            status_text = "Mendongak -> MAJU (1)"
        elif ratio_y > 0.68:
            cmd = b'4'
            status_text = "Menunduk -> MUNDUR (4)"
        else:
            cmd = b'0'
            status_text = "Posisi Netral -> STOP (0)"

    if cmd != last_cmd:
        ser.write(cmd)
        last_cmd = cmd
        print(f"Kirim: {cmd.decode()} | {status_text}")

    cv2.putText(img, status_text, (20, 45), cv2.FONT_HERSHEY_SIMPLEX, 0.85, (0, 255, 0), 2)
    cv2.imshow("Narendra - Kontrol Kepala (FaceLandmarker)", img)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        ser.write(b'0')
        break

detector.close()
cap.release()
cv2.destroyAllWindows()
ser.close()