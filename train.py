import os
import pickle
import face_recognition

# --- KONFIGURASI ---
DATABASE_PATH = 'database'
EMBEDDINGS_FILE = 'face_embeddings.pickle' # Nama file disamakan dengan main.py nanti
ALLOWED_EXTENSIONS = {'.jpg', '.jpeg', '.png'} # Filter hanya gambar

def create_embeddings():
    print("🔥 Memulai proses training wajah...")
    
    known_face_encodings = []
    known_face_names = []

    if not os.path.exists(DATABASE_PATH):
        print(f"❌ Error: Folder '{DATABASE_PATH}' tidak ditemukan.")
        return

    # Hitung total untuk statistik
    total_wajah_sukses = 0
    total_file_dilewati = 0

    for person_name in os.listdir(DATABASE_PATH):
        person_folder = os.path.join(DATABASE_PATH, person_name)
        
        # Pastikan yang dibuka adalah folder
        if os.path.isdir(person_folder):
            print(f"📂 Memproses: {person_name}...")
            
            for filename in os.listdir(person_folder):
                # --- FILTER FORMAT FILE (BARU) ---
                # Cek apakah akhiran file ada di daftar yang diizinkan
                _, ext = os.path.splitext(filename)
                if ext.lower() not in ALLOWED_EXTENSIONS:
                    continue # Lewati file non-gambar (txt, db, dll)

                image_path = os.path.join(person_folder, filename)
                
                try:
                    # Muat gambar
                    image = face_recognition.load_image_file(image_path)
                    
                    # Dapatkan encoding
                    # Kita pakai model='hog' (default) karena cepat untuk CPU.
                    # Jika foto training sangat miring/susah, bisa ganti model='cnn' (tapi lambat)
                    face_encodings = face_recognition.face_encodings(image)
                    
                    if face_encodings:
                        # Ambil encoding pertama (asumsi 1 wajah per foto training)
                        encoding = face_encodings[0]
                        known_face_encodings.append(encoding)
                        known_face_names.append(person_name)
                        total_wajah_sukses += 1
                        # print(f"   ✅ OK: {filename}") # Optional: dimatikan biar terminal bersih
                    else:
                        print(f"   ⚠️ Gagal: Tidak ada wajah di {filename}")
                        total_file_dilewati += 1

                except Exception as e:
                    print(f"   ❌ Error pada {filename}: {e}")

    # Simpan ke Pickle
    data = {
        "encodings": known_face_encodings,
        "names": known_face_names
    }

    with open(EMBEDDINGS_FILE, "wb") as f:
        pickle.dump(data, f)

    print("\n" + "="*40)
    print(f"🎉 TRAINING SELESAI!")
    print(f"📊 Total Wajah Tersimpan: {total_wajah_sukses}")
    print(f"🗑️  Total Gagal/Dilewati: {total_file_dilewati}")
    print(f"💾 File tersimpan di: {EMBEDDINGS_FILE}")
    print("="*40)

if __name__ == '__main__':
    create_embeddings()