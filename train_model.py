import pandas as pd
import numpy as np
import tensorflow as tf
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
import pickle
import os

# 1. Veriyi yükle
CSV_FILE = 'landmarks.csv'
if not os.path.exists(CSV_FILE):
    print(f"Hata: {CSV_FILE} bulunamadı! Önce extract_features.py çalıştırmalısınız.")
    exit()

df = pd.read_csv(CSV_FILE)

# 2. X ve y ayır
# Son sütun (label) hariç her şey X, sadece son sütun y
X = df.iloc[:, :-1].values
y = df.iloc[:, -1].values

# 3. Etiketleri (Harfleri) sayısallaştır
# A, B, C... -> 0, 1, 2...
encoder = LabelEncoder()
y_encoded = encoder.fit_transform(y)

# Etiket eşleşmelerini (Label Mapping) kaydet 
# (Real-time tahmin yaparken 0->A olduğunu bilmemiz gerekecek)
with open('label_encoder.pkl', 'wb') as f:
    pickle.dump(encoder, f)
print(f"Etiketler sayısallaştırıldı: {len(encoder.classes_)} farklı sınıf bulundu.")

# 4. Eğitim ve Test verisi olarak böl (%80 Eğitim, %20 Test)
X_train, X_test, y_train, y_test = train_test_split(
    X, y_encoded, test_size=0.2, random_state=42, stratify=y_encoded
)

from sklearn.utils import class_weight

# 5. Sınıf Ağırlıklarını Hesapla (Zor harflere torpil geçiyoruz)
class_weights = class_weight.compute_class_weight(
    class_weight='balanced',
    classes=np.unique(y_encoded),
    y=y_encoded
)
class_weights_dict = dict(enumerate(class_weights))

# Özellikle sorunlu harflerin (G, Ğ, S, Ş) ağırlığını Manuel olarak 2-3 kat artıralım
# Not: Encoder'daki indexlerini bulmamız lazım
for i, label in enumerate(encoder.classes_):
    if label in ['G', 'Ğ', 'S', 'Ş', 'I', 'İ', 'U', 'Ü', 'C', 'Ç']:
        class_weights_dict[i] = class_weights_dict[i] * 3.0 # Bu harflere 3 kat daha fazla odaklan

# 6. Model mimarisini oluştur (Gelişmiş Mimari)
model = tf.keras.models.Sequential([
    tf.keras.layers.Input(shape=(X_train.shape[1],)), 
    tf.keras.layers.Dense(256, activation='relu'),
    tf.keras.layers.BatchNormalization(),
    tf.keras.layers.Dropout(0.3),
    tf.keras.layers.Dense(128, activation='relu'),
    tf.keras.layers.BatchNormalization(),
    tf.keras.layers.Dropout(0.3),
    tf.keras.layers.Dense(64, activation='relu'),
    tf.keras.layers.Dense(len(encoder.classes_), activation='softmax')
])

# Modeli derle
model.compile(
    optimizer='adam', 
    loss='sparse_categorical_crossentropy', 
    metrics=['accuracy']
)

# Modeli eğit
print("Eğitim başlıyor (Zor harflere öncelik veriliyor)...")
history = model.fit(
    X_train, y_train, 
    epochs=120, # Biraz daha uzun eğitelim
    batch_size=64, 
    validation_data=(X_test, y_test),
    class_weight=class_weights_dict, # Sınıf ağırlıklarını ekledik
    verbose=1
)


# 7. Modeli kaydet
model.save('sign_language_model.h5')
print("\nEğitim tamamlandı!")
print("Model 'sign_language_model.h5' olarak kaydedildi.")
print("Etiket eşleşmeleri 'label_encoder.pkl' dosyasına kaydedildi.")

# Test başarısını yazdır
loss, accuracy = model.evaluate(X_test, y_test, verbose=0)
print(f"Test Doğruluğu (Accuracy): %{accuracy*100:.2f}")
