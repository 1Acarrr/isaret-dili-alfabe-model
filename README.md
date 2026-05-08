# 🤟 Türk İşaret Dili Alfabesi Tanıma (TİD AI)

Bu proje, MediaPipe ve TensorFlow kullanarak Türk İşaret Dili (TİD) alfabesindeki 29 harfi gerçek zamanlı olarak %98 başarı oranıyla tanıyan gelişmiş bir yapay zeka sistemidir.

![TID AI Demo](https://img.shields.io/badge/Status-Stable-green)
![Python](https://img.shields.io/badge/Python-3.8+-blue)
![MediaPipe](https://img.shields.io/badge/MediaPipe-Latest-orange)

## ✨ Öne Çıkan Özellikler

- **Çift El Desteği:** İki elin koordinatlarını eş zamanlı olarak işleyebilir.
- **Konum Bağımsızlığı (Translation Invariance):** Eliniz ekranın neresinde olursa olsun (Bilek referanslı koordinatlar sayesinde) doğru tanıma yapar.
- **Ölçekleme Özgürlüğü (Scale Invariance):** Elinizin kameraya uzaklığı veya el boyutunuz tahmini etkilemez.
- **Dinamik Hareket Algılama:** 
  - `G` ve `Ğ` arasındaki farkı elin sallanma hızından ayırt eder.
  - `S` ve `Ş` harflerini dinamik "flick" kontrolü ile ayırır.
- **Türkçe Karakter Desteği:** Pillow entegrasyonu sayesinde `Ç, Ğ, İ, Ö, Ş, Ü` harflerini ekranda kusursuz görüntüler.
- **D-Rescue Algoritması:** İşaret ve orta parmak oranlarını kontrol ederek `D` harfinin kararlılığını artırır.
- **Gürültü Engelleme:** "Sliding Window" ve "Confidence Thresholding" ile dalgalanmaları ve hatalı tahminleri minimize eder.

## 🚀 Kurulum

1. Depoyu klonlayın:
```bash
git clone https://github.com/1Acarrr/isaret-dili-alfabe-model.git
cd isaret-dili-alfabe-model
```

2. Gerekli kütüphaneleri kurun:
```bash
pip install -r requirements.txt
```

## 💻 Kullanım

Sistemi canlı kamerada başlatmak için:
```bash
python realtime_inference.py
```

Kendi verilerinizle modeli tekrar eğitmek isterseniz:
1. `dataset/` klasörüne harf bazlı klasörler ekleyin.
2. `python extract_frames.py` (Videoları karelere böler)
3. `python extract_features.py` (Koordinatları çıkarır ve veri artırımı yapar)
4. `python train_model.py` (Modeli eğitir)

## 📊 Model Performansı

- **Eğitim Verisi:** 13,000+ Örnek (Symmetry & Rotation Augmentation dahil)
- **Test Başarısı:** %98.3
- **Gecikme:** < 30ms (Gerçek zamanlı)

## 🛠️ Kullanılan Teknolojiler

- **OpenCV:** Görüntü işleme
- **MediaPipe:** El landmark tespiti
- **TensorFlow/Keras:** Derin öğrenme modeli (DNN)
- **Pillow:** Türkçe karakter renderlama
- **Scikit-learn:** Veri işleme ve değerlendirme

---
*Geliştiren: [isa acar](https://github.com/1Acarrr)*
