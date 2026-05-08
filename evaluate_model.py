import pandas as pd
import numpy as np
import tensorflow as tf
import pickle
from sklearn.metrics import confusion_matrix, classification_report

# 1. Veriyi ve Modeli Yükle
df = pd.read_csv('landmarks.csv')
X = df.iloc[:, :-1].values
y = df.iloc[:, -1].values

model = tf.keras.models.load_model('sign_language_model.h5')
with open('label_encoder.pkl', 'rb') as f:
    encoder = pickle.load(f)

# 2. Tahminleri Al
y_pred_prob = model.predict(X)
y_pred = np.argmax(y_pred_prob, axis=1)
y_true = encoder.transform(y)

# 3. Rapor Oluştur
print("\n--- HARF BAZLI BAŞARI RAPORU ---\n")
report = classification_report(y_true, y_pred, target_names=encoder.classes_)
print(report)

# 4. En Çok Karışanları Bul (Basit Mantık)
cm = confusion_matrix(y_true, y_pred)
print("\n--- EN ÇOK KARIŞAN HARF ÇİFTLERİ ---\n")
for i, row in enumerate(cm):
    for j, val in enumerate(row):
        if i != j and val > 5: # 5'ten fazla hata yapılanları göster
            print(f"Gerçek: {encoder.classes_[i]} -> Tahmin: {encoder.classes_[j]} ({val} kez karıştırıldı)")

