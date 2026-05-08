import os
import cv2
import imageio
import numpy as np

DATASET_DIR = "dataset"
FRAME_INTERVAL = 1 # Her kareyi alarak veri setini maksimum düzeyde zenginleştiriyoruz

def safe_filename(s):
    replace_map = str.maketrans("çğıöşüÇĞİÖŞÜ ", "cgiosuCGIOSU_")
    return s.translate(replace_map)

def clean_generated_frames(dataset_dir):
    """
    Orijinal gif, jpg, mp4 dosyaları dışındaki tüm oluşturulmuş frame'leri (kareleri) siler.
    Adında '_frame_' geçen dosyaları oluşturulmuş kare olarak kabul eder.
    """
    print("Mevcut oluşturulmuş frame'ler temizleniyor...")
    silinen_dosya_sayisi = 0
    
    for harf in os.listdir(dataset_dir):
        harf_path = os.path.join(dataset_dir, harf)
        if not os.path.isdir(harf_path):
            continue
            
        for file in os.listdir(harf_path):
            # Adında '_frame_' geçen ve '.jpg' olan her şeyi sil
            if file.endswith('.jpg') and ("_frame_" in file):
                try:
                    file_path = os.path.join(harf_path, file)
                    os.remove(file_path)
                    silinen_dosya_sayisi += 1
                except Exception as e:
                    print(f"Silinemedi: {file} - {e}")
                    
    print(f"Temizleme işlemi tamamlandı. Toplam {silinen_dosya_sayisi} adet frame silindi.\n")

def extract_frames(dataset_dir):
    """
    Veri setini zenginleştirmek için video ve giflerden kareler çıkarır.
    """
    print("Yeni frame'ler çıkarılıyor. Lütfen bekleyin...")
    olusturulan_kare_sayisi = 0
    
    for harf in os.listdir(dataset_dir):
        harf_path = os.path.join(dataset_dir, harf)
        if not os.path.isdir(harf_path):
            continue

        harf_lower_safe = safe_filename(harf.lower())

        for file in os.listdir(harf_path):
            file_path = os.path.join(harf_path, file)
            name, ext = os.path.splitext(file)
            ext = ext.lower()

            # GIF dosyası ise
            if ext == ".gif":
                try:
                    gif = imageio.mimread(file_path)
                    for i, frame in enumerate(gif):
                        if i % FRAME_INTERVAL == 0:
                            if hasattr(frame, 'to_numpy'):
                                frame = frame.to_numpy()
                            else:
                                frame = np.array(frame)
                            img = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
                            out_path = os.path.join(
                                harf_path, f"{harf_lower_safe}_gif_frame_{i}.jpg"
                            )
                            # Türkçe karakter içeren yollara kaydetmek için imwrite yerine imencode kullanılır
                            is_success, im_buf_arr = cv2.imencode(".jpg", img)
                            if is_success:
                                im_buf_arr.tofile(out_path)
                                olusturulan_kare_sayisi += 1
                except Exception as e:
                    print(f"GIF işlenirken hata oluştu: {file_path} - {e}")

            # Video dosyası ise
            elif ext in [".mp4", ".avi", ".mov", ".webm", ".wmv"]:
                try:
                    cap = cv2.VideoCapture(file_path)
                    if not cap.isOpened():
                        print(f"Uyarı: Video dosyası açılamadı: {file}")
                        continue
                        
                    idx = 0
                    while True:
                        ret, frame = cap.read()
                        if not ret:
                            break
                        if idx % FRAME_INTERVAL == 0:
                            # Frame boş değilse kaydet
                            if frame is not None and frame.size > 0:
                                out_path = os.path.join(
                                    harf_path, f"{harf_lower_safe}_video_frame_{idx}.jpg"
                                )
                                is_success, im_buf_arr = cv2.imencode(".jpg", frame)
                                if is_success:
                                    im_buf_arr.tofile(out_path)
                                    olusturulan_kare_sayisi += 1
                        idx += 1
                    cap.release()
                except Exception as e:
                    print(f"Video işlenirken hata oluştu: {file} - {e}")

                    
    print(f"İşlem tamamlandı! Toplam {olusturulan_kare_sayisi} adet yeni kare (frame) çıkarıldı.")

if __name__ == "__main__":
    # Önce eski kalıntıları temizle
    clean_generated_frames(DATASET_DIR)
    # Ardından veri setini büyütmek için kareleri çıkar
    extract_frames(DATASET_DIR)
