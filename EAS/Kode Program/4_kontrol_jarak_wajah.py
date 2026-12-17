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

MODEL_PATH = "blaze_face_short_range.tflite"
MODEL_URL = "https://storage.googleapis.com/mediapipe-models/face_detector/blaze_face_short_range/float16/1/blaze_face_short_range.tflite"
if not os.path.exists(MODEL_PATH):
    print(f"Mengunduh model {MODEL_PATH}...")
    urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)

base_options = python.BaseOptions(model_asset_path=MODEL_PATH)
options = vision.FaceDetectorOptions(
    base_options=base_options,
    running_mode=vision.RunningMode.VIDEO,
    min_detection_confidence=0.75
)
detector = vision.FaceDetector.create_from_options(options)

WINDOW_NAME = "Rizky - Tracking & Jarak Wajah (FaceDetector)"

# Ambang batas rasio lebar kotak wajah terhadap lebar layar (dapat dikalibrasi)
BATAS_JAUH = 0.32    # <= 32% : Wajah jauh -> Robot Maju ('1')
BATAS_DEKAT = 0.44   # >  44% : Wajah terlalu dekat -> Robot Mundur ('4')
                     # Di antara 32% - 44% : Jarak ideal -> Robot Stop ('0')

cap = cv2.VideoCapture(0)
cap.set(3, 640)
cap.set(4, 480)
last_cmd = None
last_ts = 0

try:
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

        # Garis bantu batas zona kiri (35%) dan kanan (65%) pada layar
        cv2.line(img, (int(w * 0.35), 0), (int(w * 0.35), h), (255, 255, 0), 1)
        cv2.line(img, (int(w * 0.65), 0), (int(w * 0.65), h), (255, 255, 0), 1)

        cmd = b'0'
        status_text = "STOP (Tidak ada wajah)"
        info_jarak = "Ukuran Wajah: -"

        if results.detections:
            bbox = results.detections[0].bounding_box
            x1, y1, bw, bh = bbox.origin_x, bbox.origin_y, bbox.width, bbox.height
            center_x = (x1 + bw / 2) / w
            width_ratio = bw / w
            info_jarak = f"Ukuran Wajah: {width_ratio * 100:.1f}%"

            cv2.rectangle(img, (x1, y1), (x1 + bw, y1 + bh), (255, 0, 255), 2)

            if center_x < 0.35:
                cmd = b'2'
                status_text = "Wajah di Kiri -> BELOK KIRI (2)"
            elif center_x > 0.65:
                cmd = b'3'
                status_text = "Wajah di Kanan -> BELOK KANAN (3)"
            elif width_ratio > BATAS_DEKAT:
                cmd = b'4'
                status_text = "Terlalu Dekat -> MUNDUR (4)"
            elif width_ratio > BATAS_JAUH:
                cmd = b'0'
                status_text = "Jarak Ideal -> STOP (0)"
            else:
                cmd = b'1'
                status_text = "Wajah Jauh -> MAJU (1)"

        if cmd != last_cmd:
            ser.write(cmd)
            last_cmd = cmd
            print(f"Kirim: {cmd.decode()} | {status_text} ({info_jarak})")

        cv2.putText(img, status_text, (20, 45), cv2.FONT_HERSHEY_SIMPLEX, 0.85, (0, 255, 0), 2)
        cv2.putText(img, info_jarak, (20, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
        cv2.imshow(WINDOW_NAME, img)

        key = cv2.waitKey(1) & 0xFF
        if key in (ord('q'), ord('Q'), 27) or cv2.getWindowProperty(WINDOW_NAME, cv2.WND_PROP_VISIBLE) < 1:
            break
finally:
    ser.write(b'0')
    print("Robot dihentikan (0) & koneksi COM5 ditutup.")
    detector.close()
    cap.release()
    cv2.destroyAllWindows()
    ser.close()