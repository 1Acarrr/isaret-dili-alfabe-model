import cv2
import mediapipe as mp
import numpy as np
import tensorflow as tf
import pickle
import os
from PIL import Image, ImageDraw, ImageFont
import collections

# 1. Gerekli dosyaları ve modeli yükle
model = tf.keras.models.load_model('sign_language_model.h5')
with open('label_encoder.pkl', 'rb') as f:
    encoder = pickle.load(f)

# Tahminleri yumuşatmak için kuyruk
predictions_queue = collections.deque(maxlen=10)
# Hareket takibi için kuyruk (Bilek konumu)
wrist_history = collections.deque(maxlen=15)

def put_turkish_text(img, text, position, font_size=50, color=(0, 255, 0)):
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img_pil = Image.fromarray(img_rgb)
    draw = ImageDraw.Draw(img_pil)
    
    font_path = "C:/Windows/Fonts/arial.ttf"
    if not os.path.exists(font_path): font_path = "arial.ttf"
    
    try:
        font = ImageFont.truetype(font_path, font_size)
    except:
        font = ImageFont.load_default()
        
    draw.text(position, text, font=font, fill=color)
    return cv2.cvtColor(np.array(img_pil), cv2.COLOR_RGB2BGR)

# 2. Mediapipe modülleri
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(static_image_mode=False, max_num_hands=2, min_detection_confidence=0.5)
mp_draw = mp.solutions.drawing_utils

# 3. Kamera başlat
cap = cv2.VideoCapture(0)
print("\n--- SİSTEM HAZIR: HAREKET ALGILAMA AKTİF (Ğ) ---")
# Hareket Takibi (Sadece G -> Ğ ayrımı için)
wrist_history = collections.deque(maxlen=15)

while cap.isOpened():
    success, img = cap.read()
    if not success: break

    img = cv2.flip(img, 1)
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    results = hands.process(img_rgb)

    if results.multi_hand_landmarks:
        hands_list = []
        for i in range(len(results.multi_hand_landmarks)):
            label = results.multi_handedness[i].classification[0].label
            hands_list.append({"label": label, "landmarks": results.multi_hand_landmarks[i]})
        
        left_lm = next((h["landmarks"] for h in hands_list if h["label"] == "Left"), None)
        right_lm = next((h["landmarks"] for h in hands_list if h["label"] == "Right"), None)
        
        # Hareket Hesabı (Aktif elin bilek hareketine bakıyoruz)
        active_hand = right_lm if right_lm else left_lm
        if active_hand:
            wrist_history.append((active_hand.landmark[0].x, active_hand.landmark[0].y))
        
        movement_score = 0
        if len(wrist_history) >= 10:
            arr = np.array(wrist_history)
            movement_score = np.std(arr[:, 0]) + np.std(arr[:, 1])

        # Eller arası bağıntı (Orijinal Kararlı Mantık)
        rel_v = [0.0, 0.0, 0.0]
        if left_lm and right_lm:
            rel_v = [
                right_lm.landmark[0].x - left_lm.landmark[0].x,
                right_lm.landmark[0].y - left_lm.landmark[0].y,
                right_lm.landmark[0].z - left_lm.landmark[0].z
            ]
        
        hand_data = []
        
        # 1. SOL EL (Scaling Uygulanmış)
        if left_lm:
            mp_draw.draw_landmarks(img, left_lm, mp_hands.HAND_CONNECTIONS)
            p0, p5 = left_lm.landmark[0], left_lm.landmark[5]
            dist_l = np.sqrt((p0.x-p5.x)**2 + (p0.y-p5.y)**2 + (p0.z-p5.z)**2)
            if dist_l == 0: dist_l = 1
            base_x, base_y, base_z = p0.x, p0.y, p0.z
            hand_data.extend([0.0, 0.0, 0.0])
            for i in range(1, 21):
                lm = left_lm.landmark[i]
                hand_data.extend([(lm.x-base_x)/dist_l, (lm.y-base_y)/dist_l, (lm.z-base_z)/dist_l])
        else:
            hand_data.extend([0.0] * 63)

        # 2. SAĞ EL (Scaling Uygulanmış + Relation)
        if right_lm:
            mp_draw.draw_landmarks(img, right_lm, mp_hands.HAND_CONNECTIONS)
            p0, p5 = right_lm.landmark[0], right_lm.landmark[5]
            dist_r = np.sqrt((p0.x-p5.x)**2 + (p0.y-p5.y)**2 + (p0.z-p5.z)**2)
            if dist_r == 0: dist_r = 1
            dist_ref = dist_r
            base_x, base_y, base_z = p0.x, p0.y, p0.z
            hand_data.extend([rel_v[0]/dist_ref, rel_v[1]/dist_ref, rel_v[2]/dist_ref])
            for i in range(1, 21):
                lm = right_lm.landmark[i]
                hand_data.extend([(lm.x-base_x)/dist_ref, (lm.y-base_y)/dist_ref, (lm.z-base_z)/dist_ref])
        else:
            hand_data.extend([0.0] * 63)
            
        input_data = np.array([hand_data[:126]])
        prediction = model.predict(input_data, verbose=0)
        class_id = np.argmax(prediction)
        confidence = prediction[0][class_id]
        
        if confidence > 0.7:
            label = encoder.inverse_transform([class_id])[0]
            
            # --- ÖZEL DÜZELTME MANTIKLARI ---
            
            # 1. Ğ Düzenlemesi (Sallanma varsa)
            if label == 'G' and movement_score > 0.015:
                label = 'Ğ'
            
            # 2. D-Kurtarma Mantığı (Ş ile karışmasını engellemek için)
            # D harfinde işaret parmağı (8. nokta) havada olmalıdır.
            if label == 'Ş' or label == 'S':
                # Aktif elin işaret parmağı uzantısına bak
                if active_hand:
                    p0 = active_hand.landmark[0]
                    p5 = active_hand.landmark[5]
                    p8 = active_hand.landmark[8]
                    # Bilek-İşaret parmağı (Tip ve Kök)
                    p0, p5, p8 = active_hand.landmark[0], active_hand.landmark[5], active_hand.landmark[8]
                    # Bilek-Orta parmak (Tip)
                    p9, p12 = active_hand.landmark[9], active_hand.landmark[12]
                    
                    base_dist = np.sqrt((p0.x-p5.x)**2 + (p0.y-p5.y)**2 + (p0.z-p5.z)**2)
                    index_tip_dist = np.sqrt((p0.x-p8.x)**2 + (p0.y-p8.y)**2 + (p0.z-p8.z)**2)
                    middle_tip_dist = np.sqrt((p0.x-p12.x)**2 + (p0.y-p12.y)**2 + (p0.z-p12.z)**2)
                    
                    # D harfi için: İşaret parmağı havada (oran > 1.7), Orta parmak aşağıda (oran < 1.4)
                    if base_dist > 0:
                        index_ratio = index_tip_dist / base_dist
                        middle_ratio = middle_tip_dist / base_dist
                        
                        if index_ratio > 1.7 and middle_ratio < 1.4:
                            label = 'D'


                
            predictions_queue.append(label)
        
        if predictions_queue:
            common_label = collections.Counter(predictions_queue).most_common(1)[0][0]
            if collections.Counter(predictions_queue)[common_label] > 5:
                # Özel harfleri farklı renkle vurgula
                color = (255, 255, 0) if common_label in ['Ğ', 'D'] else (0, 255, 0)
                img = put_turkish_text(img, f"Harf: {common_label} (%{confidence*100:.1f})", (20, 40), color=color)
            else:
                img = put_turkish_text(img, "Anlasilmaya calisiliyor...", (20, 40), font_size=40, color=(255, 165, 0))
    else:
        wrist_history.clear()
        predictions_queue.clear()
        img = put_turkish_text(img, "El Bekleniyor...", (20, 40), font_size=40, color=(0, 0, 255))

    cv2.imshow("Isaret Dili Yapay Zeka Tanima", img)
    if cv2.waitKey(1) & 0xFF == ord('q'): break

cap.release()
cv2.destroyAllWindows()

