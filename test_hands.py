import cv2
import mediapipe as mp

mp_hands = mp.solutions.hands
# Model karmaşıklığını 1 (daha hassas) yapıyoruz
hands = mp_hands.Hands(
    static_image_mode=False, 
    max_num_hands=2, 
    min_detection_confidence=0.3, 
    min_tracking_confidence=0.3,
    model_complexity=1
)
mp_draw = mp.solutions.drawing_utils

cap = cv2.VideoCapture(0)
# Kamera çözünürlüğünü artırmayı deniyoruz
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

print("Test başlatıldı. Çözünürlük artırıldı. İki elinizi de gösterin.")

while cap.isOpened():
    success, img = cap.read()
    if not success: break
    
    img = cv2.flip(img, 1)
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    results = hands.process(img_rgb)
    
    count = 0
    if results.multi_hand_landmarks:
        count = len(results.multi_hand_landmarks)
        for hand_landmarks in results.multi_hand_landmarks:
            mp_draw.draw_landmarks(img, hand_landmarks, mp_hands.HAND_CONNECTIONS)
            
    cv2.putText(img, f"Tespit edilen el: {count}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
    cv2.imshow("Test", img)
    
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
