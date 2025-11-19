import os
import shutil

# --- PENGATURAN ---
# Ganti nama folder ini sesuai nama folder hasil extract Anda
folder_sumber = 'lfw_funneled' 

# Folder baru untuk hasil seleksi
folder_tujuan = 'Dataset_Absensi_Siap'

# Syarat minimal foto
min_foto = 3

# Batasi jumlah orang yang diambil (biar RAM tidak meledak saat run absensi)
# Ubah jadi 1000 jika ingin semua yang memenuhi syarat
max_orang = 50 
# ------------------

def seleksi_dataset_lokal():
    # Cek apakah folder sumber ada
    if not os.path.exists(folder_sumber):
        print(f"❌ Error: Folder sumber '{folder_sumber}' tidak ditemukan!")
        print("Pastikan Anda sudah extract zip LFW dan nama foldernya sesuai.")
        return

    # Buat folder tujuan baru
    if not os.path.exists(folder_tujuan):
        os.makedirs(folder_tujuan)
        print(f"📁 Membuat folder baru: {folder_tujuan}")

    print("🚀 Memulai proses seleksi...")
    
    jumlah_orang_lolos = 0
    list_orang = os.listdir(folder_sumber)

    for nama_orang in list_orang:
        path_orang_sumber = os.path.join(folder_sumber, nama_orang)
        
        # Pastikan yang dicek adalah folder, bukan file nyasar
        if os.path.isdir(path_orang_sumber):
            
            # Hitung jumlah foto di dalamnya (jpg/png)
            foto_files = [f for f in os.listdir(path_orang_sumber) if f.lower().endswith(('jpg', 'png', 'jpeg'))]
            jumlah_foto = len(foto_files)

            # LOGIKA SELEKSI
            if jumlah_foto >= min_foto:
                path_orang_tujuan = os.path.join(folder_tujuan, nama_orang)
                
                # Salin folder dari sumber ke tujuan
                shutil.copytree(path_orang_sumber, path_orang_tujuan, dirs_exist_ok=True)
                
                jumlah_orang_lolos += 1
                print(f"✅ [LOLOS] {nama_orang}: {jumlah_foto} foto -> Disalin.")
                
                # Cek limit
                if jumlah_orang_lolos >= max_orang:
                    print(f"\n✋ Batas {max_orang} orang tercapai. Berhenti.")
                    break
    
    print("-" * 40)
    print(f"🎉 Selesai! Dataset bersih ada di folder: '{folder_tujuan}'")
    print(f"Total Orang: {jumlah_orang_lolos}")
    print("Gunakan folder ini untuk sistem absensi Anda.")

if __name__ == "__main__":
    seleksi_dataset_lokal()