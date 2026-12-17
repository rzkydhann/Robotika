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

MODEL_PATH = "pose_landmarker_lite.task"
MODEL_URL = "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/1/pose_landmarker_lite.task"
if not os.path.exists(MODEL_PATH):
    print(f"Mengunduh model {MODEL_PATH}...")
    urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)

base_options = python.BaseOptions(model_asset_path=MODEL_PATH)
options = vision.PoseLandmarkerOptions(
    base_options=base_options,
    running_mode=vision.RunningMode.VIDEO,
    num_poses=1,
    min_pose_detection_confidence=0.7,
    min_tracking_confidence=0.7
)
detector = vision.PoseLandmarker.create_from_options(options)

POSE_CONNECTIONS = [(11, 12), (11, 13), (13, 15), (12, 14), (14, 16)]
WINDOW_NAME = "Faris - Kontrol Pose Tubuh (PoseLandmarker)"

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

        cmd = b'0'
        status_text = "STOP (Tubuh tidak terdeteksi)"

        if results.pose_landmarks:
            lm = results.pose_landmarks[0]

            for a, b in POSE_CONNECTIONS:
                cv2.line(img, (int(lm[a].x * w), int(lm[a].y * h)),
                         (int(lm[b].x * w), int(lm[b].y * h)), (0, 255, 0), 3)
            for idx in [0, 11, 12, 13, 14, 15, 16]:
                cv2.circle(img, (int(lm[idx].x * w), int(lm[idx].y * h)), 6, (255, 0, 255), -1)

            # Landmark: Hidung(0), Bahu Kiri(11), Bahu Kanan(12), Pergelangan Kiri(15), Pergelangan Kanan(16)
            nose_y = lm[0].y
            kiri_di_atas_bahu = (lm[15].visibility > 0.6) and (lm[15].y < lm[11].y - 0.05)
            kanan_di_atas_bahu = (lm[16].visibility > 0.6) and (lm[16].y < lm[12].y - 0.05)

            # Tangan lurus tinggi di atas kepala (jauh di atas titik hidung)
            kiri_tinggi = kiri_di_atas_bahu and (lm[15].y < nose_y - 0.12)
            kanan_tinggi = kanan_di_atas_bahu and (lm[16].y < nose_y - 0.12)

            if kiri_tinggi and kanan_tinggi:
                cmd = b'1'
                status_text = "Dua Tangan Tinggi -> MAJU (1)"
            elif kiri_di_atas_bahu and kanan_di_atas_bahu:
                cmd = b'4'
                status_text = "Tangan di Kepala -> MUNDUR (4)"
            elif kiri_di_atas_bahu:
                cmd = b'3'
                status_text = "Tangan Kiri Naik -> BELOK KIRI (2)"
            elif kanan_di_atas_bahu:
                cmd = b'2'
                status_text = "Tangan Kanan Naik -> BELOK KANAN (3)"
            else:
                cmd = b'0'
                status_text = "Tangan Turun -> STOP (0)"

        if cmd != last_cmd:
            ser.write(cmd)
            last_cmd = cmd
            print(f"Kirim: {cmd.decode()} | {status_text}")

        cv2.putText(img, status_text, (20, 45), cv2.FONT_HERSHEY_SIMPLEX, 0.85, (0, 255, 0), 2)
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