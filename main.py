import cv2
import numpy as np
import face_recognition
from ultralytics import YOLO
import pandas as pd
from datetime import datetime
import os
import pickle
import urllib.request

# --- KONFIGURASI ---
ENCODINGS_PATH = 'face_embeddings.pickle' # Pastikan file ini ada (hasil train.py)
ATTENDANCE_FILE = 'absensi.csv'
MODEL_FILE = 'yolov8n-face.pt'
RECOGNITION_COOLDOWN = 30 
CONFIDENCE_THRESHOLD = 0.5 

# --- PENGATURAN PERFORMA (RAHASIA NGEBUT) ---
# 1. Skala Resize (0.25 artinya ukuran gambar jadi 1/4 dari aslinya)
SCALE_FACTOR = 0.25 
# 2. Berapa frame yang mau dilewati sebelum scan wajah lagi?
FRAME_SKIP = 3 

# --- 1. CEK & DOWNLOAD MODEL ---
if not os.path.exists(MODEL_FILE):
    print(f"📥 Download model YOLO otomatis...")
    url = 'https://github.com/akanametov/yolo-face/releases/download/v0.0.0/yolov8n-face.pt'
    try:
        urllib.request.urlretrieve(url, MODEL_FILE)
    except Exception as e:
        print(f"❌ Gagal download: {e}")
        exit()

print("👁️ Memuat YOLOv8...")
yolo_model = YOLO(MODEL_FILE)

# --- 2. MUAT DATABASE WAJAH (PICKLE) ---
print("🧠 Memuat Database Wajah...")
known_face_encodings = []
known_face_names = []

if os.path.exists(ENCODINGS_PATH):
    try:
        with open(ENCODINGS_PATH, "rb") as f:
            data = pickle.load(f)
            known_face_encodings = data["encodings"]
            known_face_names = data["names"]
        print(f"✅ Siap! {len(known_face_names)} wajah dimuat.")
    except:
        print("⚠️ File pickle error.")
else:
    print("⚠️ File pickle tidak ada. Jalankan train.py dulu.")

# --- 3. FUNGSI LOG ABSENSI ---
def log_attendance(name):
    now = datetime.now()
    date_str = now.strftime('%Y-%m-%d')
    time_str = now.strftime('%H:%M:%S')
    
    if not os.path.exists(ATTENDANCE_FILE):
        df = pd.DataFrame(columns=['Nama', 'Tanggal', 'Check-In', 'Check-Out'])
    else:
        try:
            df = pd.read_csv(ATTENDANCE_FILE)
        except:
            return

    df['Tanggal'] = df['Tanggal'].astype(str)
    mask = (df['Nama'] == name) & (df['Tanggal'] == date_str)
    
    if not df[mask].empty:
        idx = df[mask].index[0]
        if pd.isna(df.loc[idx, 'Check-Out']) or str(df.loc[idx, 'Check-Out']).strip() == '':
            df.loc[idx, 'Check-Out'] = time_str
            df.to_csv(ATTENDANCE_FILE, index=False)
            print(f"👋 CHECK-OUT: {name}")
    else:
        new_entry = {'Nama': name, 'Tanggal': date_str, 'Check-In': time_str, 'Check-Out': ''}
        df = pd.concat([df, pd.DataFrame([new_entry])], ignore_index=True)
        df.to_csv(ATTENDANCE_FILE, index=False)
        print(f"✅ CHECK-IN : {name}")

# --- 4. MAIN LOOP (OPTIMIZED) ---
cap = cv2.VideoCapture(0)
last_recognition_time = {}
frame_count = 0 # Penghitung frame

# Variabel untuk menyimpan hasil deteksi sementara (agar tidak hilang saat skip frame)
current_locations = []
current_names = []

print("\n🚀 SISTEM NGEBUT SIAP! (Tekan 'q' keluar)")

while True:
    ret, frame = cap.read()
    if not ret: break

    # --- TRIK 1: RESIZE GAMBAR ---
    # Kita proses versi kecilnya saja biar ringan
    small_frame = cv2.resize(frame, (0, 0), fx=SCALE_FACTOR, fy=SCALE_FACTOR)
    
    # --- TRIK 2: SKIP FRAME ---
    # Kita hanya menjalankan YOLO & Face Recognition setiap 3 frame sekali
    if frame_count % FRAME_SKIP == 0:
        
        # Reset data sementara
        current_locations = []
        current_names = []

        # A. Deteksi YOLO pada gambar KECIL
        results = yolo_model(small_frame, verbose=False, conf=0.5)

        for result in results:
            for box in result.boxes:
                # Koordinat ini masih dalam skala kecil (0.25)
                x1_s, y1_s, x2_s, y2_s = map(int, box.xyxy[0])
                
                # Validasi ukuran kotak
                if (x2_s - x1_s) < 5 or (y2_s - y1_s) < 5: continue

                # B. Recognition (Encoding)
                # Crop wajah dari frame kecil
                face_roi_small = small_frame[y1_s:y2_s, x1_s:x2_s]
                rgb_face_small = cv2.cvtColor(face_roi_small, cv2.COLOR_BGR2RGB)
                
                # Hitung encoding
                face_encodings = face_recognition.face_encodings(rgb_face_small)
                
                name = "Unknown"
                if face_encodings and len(known_face_encodings) > 0:
                    encoding = face_encodings[0]
                    matches = face_recognition.compare_faces(known_face_encodings, encoding, tolerance=CONFIDENCE_THRESHOLD)
                    face_distances = face_recognition.face_distance(known_face_encodings, encoding)
                    
                    if len(face_distances) > 0:
                        best_match_index = np.argmin(face_distances)
                        if matches[best_match_index]:
                            name = known_face_names[best_match_index]
                            
                            # Log Absensi
                            curr_ts = datetime.now().timestamp()
                            if name not in last_recognition_time or (curr_ts - last_recognition_time[name] > RECOGNITION_COOLDOWN):
                                log_attendance(name)
                                last_recognition_time[name] = curr_ts

                # Simpan koordinat ASLI (dikali 4 biar balik ke ukuran besar)
                # Kebalikan dari 0.25 adalah 4
                inv_scale = int(1 / SCALE_FACTOR) 
                x1 = x1_s * inv_scale
                y1 = y1_s * inv_scale
                x2 = x2_s * inv_scale
                y2 = y2_s * inv_scale

                current_locations.append((x1, y1, x2, y2))
                current_names.append(name)

    # --- GAMBAR HASIL (Setiap Frame) ---
    # Kita gambar menggunakan data terakhir yang kita punya (walaupun sedang skip frame)
    for (x1, y1, x2, y2), name in zip(current_locations, current_names):
        color = (0, 255, 0) if name != "Unknown" else (0, 0, 255)
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
        cv2.rectangle(frame, (x1, y1 - 30), (x2, y1), color, cv2.FILLED)
        cv2.putText(frame, name, (x1 + 5, y1 - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)

    frame_count += 1
    cv2.imshow('Absensi Cepat', frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()