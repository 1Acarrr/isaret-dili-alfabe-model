import os
import cv2
import mediapipe as mp
import pandas as pd
import numpy as np

DATASET_DIR = "dataset"
OUTPUT_CSV = "landmarks.csv"

# Mediapipe modüllerini başlatıyoruz
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(
    static_image_mode=True, # Resimler üzerinde çalıştığımız için True
    max_num_hands=2,        # Çift el desteği için 2 yapıyoruz
    min_detection_confidence=0.5
)

def extract_features():
    data = []
    
    print("Özellik çıkarımı (Çift El Desteği) başlatılıyor...")
    
    # Harf klasörlerini geziyoruz
    for harf in os.listdir(DATASET_DIR):
        harf_path = os.path.join(DATASET_DIR, harf)
        if not os.path.isdir(harf_path):
            continue
            
        print(f"[{harf}] harfi için özellikler çıkarılıyor...")
        
        for file in os.listdir(harf_path):
            if not file.endswith(".jpg"):
                continue
                
            file_path = os.path.join(harf_path, file)
            
            try:
                stream = open(file_path, "rb")
                bytes_array = bytearray(stream.read())
                numpy_array = np.asarray(bytes_array, dtype=np.uint8)
                img = cv2.imdecode(numpy_array, cv2.IMREAD_COLOR)
                stream.close()
            except Exception:
                continue
            
            if img is None:
                continue

            img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            results = hands.process(img_rgb)

            if results.multi_hand_landmarks:
                hands_list = []
                for i in range(len(results.multi_hand_landmarks)):
                    label = results.multi_handedness[i].classification[0].label
                    hands_list.append({
                        "label": label,
                        "landmarks": results.multi_hand_landmarks[i]
                    })
                
                left_lm = next((h["landmarks"] for h in hands_list if h["label"] == "Left"), None)
                right_lm = next((h["landmarks"] for h in hands_list if h["label"] == "Right"), None)
                
                # Eller arası bağıntı (Relative Position Vector)
                # Sağ elin sol ele göre nerede olduğunu söyler
                rel_v = [0.0, 0.0, 0.0]
                if left_lm and right_lm:
                    rel_v = [
                        right_lm.landmark[0].x - left_lm.landmark[0].x,
                        right_lm.landmark[0].y - left_lm.landmark[0].y,
                        right_lm.landmark[0].z - left_lm.landmark[0].z
                    ]

                def get_hand_coords(h_landmarks, is_right=False, rel_vector=[0,0,0], mirror=False):
                    if not h_landmarks:
                        return [0.0] * 63
                    
                    # Bilek ve İşaret Parmağı Kökü (Landmark 5) arasındaki mesafeyi bul (Normalizasyon için)
                    # Bu sayede elin kameraya yakınlığı/uzaklığı önemsizleşir
                    p0 = h_landmarks.landmark[0]
                    p5 = h_landmarks.landmark[5]
                    dist = np.sqrt((p0.x - p5.x)**2 + (p0.y - p5.y)**2 + (p0.z - p5.z)**2)
                    if dist == 0: dist = 1
                    
                    base_x, base_y, base_z = p0.x, p0.y, p0.z
                    coords = []
                    
                    # Bilek konumu (Ölçeklenmiş)
                    if is_right:
                        vx, vy, vz = rel_vector
                        if mirror: vx = -vx
                        coords.extend([vx/dist, vy/dist, vz/dist])
                    else:
                        coords.extend([0.0, 0.0, 0.0])

                    # Diğer 20 nokta (1'den 21'e) - Hepsi mesafeye oranlanıyor
                    for i in range(1, 21):
                        lm = h_landmarks.landmark[i]
                        x = (lm.x - base_x) / dist
                        if mirror: x = -x
                        y = (lm.y - base_y) / dist
                        z = (lm.z - base_z) / dist
                        coords.extend([x, y, z])
                    return coords


                # 1. ORİJİNAL SATIR
                row_orig = get_hand_coords(left_lm) + get_hand_coords(right_lm, is_right=True, rel_vector=rel_v) + [harf]
                
                # 2. SİMETRİK SATIR
                rev_rel_v = [-v for v in rel_v]
                row_mirror = get_hand_coords(right_lm, mirror=True) + get_hand_coords(left_lm, is_right=True, rel_vector=rev_rel_v, mirror=True) + [harf]
                
                # --- DATA AUGMENTATION (KOORDİNAT ROTASYONU) ---
                def rotate_landmarks(row_data, angle_deg):
                    # Harf etiketini ayır
                    coords = row_data[:-1]
                    label = row_data[-1]
                    angle_rad = np.radians(angle_deg)
                    cos_a, sin_a = np.cos(angle_rad), np.sin(angle_rad)
                    
                    rotated_coords = []
                    # Her 3'lü (x, y, z) grubunu döndür
                    for i in range(0, len(coords), 3):
                        x, y, z = coords[i], coords[i+1], coords[i+2]
                        # Z ekseni etrafında (X-Y düzleminde) döndürme
                        x_new = x * cos_a - y * sin_a
                        y_new = x * sin_a + y * cos_a
                        rotated_coords.extend([x_new, y_new, z])
                    
                    return rotated_coords + [label]

                # Orijinal ve aynalanmış satırları ve onların döndürülmüş hallerini ekle
                for r in [row_orig, row_mirror]:
                    data.append(r) # Normal hali
                    data.append(rotate_landmarks(r, 15))  # +15 derece
                    data.append(rotate_landmarks(r, -15)) # -15 derece





    if len(data) > 0:
        # Sütun isimleri (x0, y0, z0 ... x41, y41, z41, label) -> 21*2=42 nokta
        columns = []
        for i in range(42):
            columns.extend([f"x{i}", f"y{i}", f"z{i}"])
        columns.append("label")

        df = pd.DataFrame(data, columns=columns)
        df.to_csv(OUTPUT_CSV, index=False, encoding='utf-8')
        print(f"\nİşlem tamamlandı! Toplam {len(data)} adet görüntü işlendi.")
        print(f"Veriler (Çift El Destekli) '{OUTPUT_CSV}' dosyasına kaydedildi.")
    else:
        print("\nEl tespit edilemedi!")

if __name__ == "__main__":
    extract_features()

