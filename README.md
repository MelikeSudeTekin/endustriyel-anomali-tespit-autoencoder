# Endüstriyel Anomali Tespit Sistemi (Autoencoder)

Yalnızca **6 sayısal endüstriyel sensör verisinden** (`Temperature`, `Vibration`, `Pressure`, `Motor_RPM`, `Current`, `Working_Hours`) normal çalışma örüntüsünü öğrenen, yeniden oluşturma hatası (*reconstruction error*) tabanlı **TensorFlow/Keras Autoencoder** anomali tespit sistemidir.

> **Kapsam Notu:** Fabrika arşivindeki ilgisiz kayıtlar (**A-102** NLP yorum sınıflandırma, **A-104** personel devam takip arayüzü, **A-105** Softmax / Categorical Crossentropy / 100 epoch eski yapılandırması, **A-106** satış tahmini ve **A-108** haftalık personel yemek menüsü) bu projenin kapsamı dışındadır ve model tasarımında/eğitiminde kesinlikle kullanılmamıştır.

---

## 1. Proje Dosya Yapısı

```text
.
├── train.py                  # Veri üretimi, ön işleme, 3 kayıp fonksiyonu deneyi, grafikler ve model kaydı
├── predict.py                # Kaydedilen modelle yeniden yükleme doğrulaması (np.allclose) ve 8 sistem testi
├── factory_dataset.csv       # 1.650 kayıtlık (1.500 normal + 150 anomali) sentetik fabrika sensör veri seti
├── anomaly_model.keras       # Doğrulama ortak MSE'sine göre seçilen en iyi model (Model C - Huber)
├── scaler.pkl                # Yalnızca eğitim verisine fit edilmiş StandardScaler (joblib)
├── config.json               # En iyi model meta verileri, P95 anomali eşiği ve referans doğrulama örnekleri
├── results.csv               # 3 modelin karşılaştırmalı performans metrikleri ve Confusion Matrix değerleri
├── plots/
│   ├── loss_curves.png                        # Eğitim / doğrulama kayıp eğrileri
│   ├── confusion_matrices.png                 # Test kümesi Confusion Matrix karşılaştırması
│   ├── reconstruction_error_distributions.png # Normal vs Anomali yeniden oluşturma hatası dağılımları
│   └── metrics_comparison.png                 # Accuracy, Precision, Recall ve F1-Score karşılaştırması
├── requirements.txt          # Python bağımlılıkları
├── README.md                 # Proje dokümantasyonu ve 7 teknik sorunun gerçek deney çıktılarıyla yanıtları
└── AI_LOG.md                 # Geliştirme süreci, karşılaşılan sorunlar/düzeltmeler ve doğrulama günlüğü
```

---

## 2. Kurulum ve Çalıştırma

Proje **Python 3.12** ve **TensorFlow 2.22.1** ortamında geliştirilip doğrulanmıştır.

```bash
# 1. Bağımlılıkları yükleyin
pip install -r requirements.txt

# 2. Veri setini üretin, 3 modeli eğitin, grafikleri ve en iyi modeli kaydedin
python train.py

# 3. Kaydedilen modeli yeniden yükleyip np.allclose eşleşmesini ve 8 doğrulama testini çalıştırın
python predict.py

# (Opsiyonel) Bir CSV dosyası üzerinde toplu anomali tahmini çalıştırın
python predict.py --csv factory_dataset.csv
```

---

## 3. Veri Seti ve Ön İşleme Özeti

### 3.1 Veri Seti (`factory_dataset.csv`)
- **Sabit Seed:** `42`
- **Toplam Kayıt:** `1.650` (**1.500 normal** `Is_Anomaly=0`, **150 anomali** `Is_Anomaly=1`)
- **6 Sayısal Sensör ve Normal Aralıklar:**

| Sensör Sütunu | Normal Aralık | Üretilen Normal Min–Maks |
| :--- | :---: | :---: |
| `Temperature` | `35 - 65` | `35.99 - 63.68` |
| `Vibration` | `0.1 - 1.5` | `0.20 - 1.50` |
| `Pressure` | `2 - 5` | `2.14 - 4.86` |
| `Motor_RPM` | `1000 - 1800` | `1007.00 - 1785.90` |
| `Current` | `5 - 15` | `5.48 - 14.64` |
| `Working_Hours` | `1 - 24` | `1.01 - 23.99` |

- **Anomali Senaryoları (150 kayıt, 3 senaryo × 50 kayıt):**
  1. **Aşırı Sıcaklık + Yüksek Akım (`A-107`):** `Temperature ∈ [76, 112]`, `Current ∈ [18, 28]`
  2. **Aşırı Titreşim (`A-101`):** `Vibration ∈ [2.5, 5.2]` (mekanik gevşeme / rulman arızası)
  3. **Basınç ve Motor Devri Anormalliği (`A-101` / `A-107`):** Aşırı basınç + yüksek devir (`Pressure ∈ [6.4, 9.2]`, `Motor_RPM ∈ [2100, 2600]`) ve basınç düşüşü + düşük devir (`Pressure ∈ [0.3, 1.1]`, `Motor_RPM ∈ [350, 720]`)

### 3.2 Veri Bölünmesi, Ölçeklendirme ve Dizi Boyutları (`shape`)
- **Normal Kayıtların Bölünmesi (1.500 kayıt):**
  - `%70` Eğitim: `1.050` normal kayıt
  - `%10` Doğrulama: `150` normal kayıt
  - `%20` Test (normal): `300` normal kayıt
- **Anomalili Kayıtlar (150 kayıt):** Eğitim ve doğrulamaya **kesinlikle dahil edilmemiş**, yalnızca test kümesine eklenmiştir.
- **Ölçeklendirme:** `StandardScaler` yalnızca `X_train (1050, 6)` üzerine `fit_transform` edilmiş, `X_val` ve `X_test` üzerine yalnızca `transform` uygulanmıştır (veri sızıntısı önlenmiştir).
- **Model Girdi ve Hedef Boyutları:**
  - `X_train_scaled` (Girdi) ve `Y_train` (Hedef): `(1050, 6)`
  - `X_val_scaled` (Girdi) ve `Y_val` (Hedef): `(150, 6)`
  - `X_test_scaled` (Girdi): `(450, 6)` (`300` normal + `150` anomali)
  - `y_test` (Yalnızca değerlendirme etiketi): `(450,)`

---

## 4. Autoencoder Mimarisi ve Parametre Hesabı

```text
Giriş (6)
  -> Dense(64, relu)   [Encoder]
  -> Dense(32, relu)   [Encoder]
  -> Dense(16, relu)   [Encoder]
  -> Dense(3, relu)    [Bottleneck / Darboğaz]
  -> Dense(16, relu)   [Decoder]
  -> Dense(32, relu)   [Decoder]
  -> Dense(64, relu)   [Decoder]
  -> Dense(6, linear)  [Çıkış / Yeniden Oluşturma]
```

| Katman | Giriş Boyutu | Çıkış Boyutu | Aktivasyon | Parametre Hesabı (`Giriş × Çıkış + Bias`) | Parametre Sayısı |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `encoder_dense_64` | 6 | 64 | `relu` | `6 × 64 + 64` | 448 |
| `encoder_dense_32` | 64 | 32 | `relu` | `64 × 32 + 32` | 2.080 |
| `encoder_dense_16` | 32 | 16 | `relu` | `32 × 16 + 16` | 528 |
| `bottleneck_dense_3` | 16 | 3 | `relu` | `16 × 3 + 3` | 51 |
| `decoder_dense_16` | 3 | 16 | `relu` | `3 × 16 + 16` | 64 |
| `decoder_dense_32` | 16 | 32 | `relu` | `16 × 32 + 32` | 544 |
| `decoder_dense_64` | 32 | 64 | `relu` | `32 × 64 + 64` | 2.112 |
| `reconstruction_output` | 64 | 6 | `linear` | `64 × 6 + 6` | 390 |
| **TOPLAM** | — | — | — | **Matematiksel Toplam = `model.count_params()`** | **6.217** |

### 4.1 Katman Tasarımı, Aktivasyonlar ve Model Hedefi
- **Giriş ve Çıkış Nöron Sayısı (`6`):** Model yalnızca 6 sayısal sensör özelliğini alır ve aynı 6 sensör değerini yeniden oluşturur.
- **Gizli Katman Aktivasyonları (`relu`):** Sensörler arasındaki doğrusal olmayan ilişkileri öğrenmek ve gradyan sönümlemesini önlemek için seçilmiştir.
- **Çıkış Katmanı Aktivasyonu (`linear`):** `StandardScaler` ile ölçeklenen sensör değerleri negatif ve pozitif reel eksende sınırsız dağıldığı için `sigmoid` veya `softmax` yerine doğrusal (`linear`) aktivasyon kullanılmıştır.
- **Model Hedefi ($Y = X$):** Autoencoder gözetimsiz öz-kodlama (*self-reconstruction*) yapar; sınıf etiketi tahmin etmek yerine normal çalışma verisini minimum yeniden oluşturma hatasıyla geri üretmeyi hedefler.

### 4.2 Gerçek `model.summary()` Doğrulama Çıktısı

```text
Model: "Template_Autoencoder"
┌─────────────────────────────────┬────────────────────────┬───────────────┐
│ Layer (type)                    │ Output Shape           │       Param # │
├─────────────────────────────────┼────────────────────────┼───────────────┤
│ sensor_input (InputLayer)       │ (None, 6)              │             0 │
├─────────────────────────────────┼────────────────────────┼───────────────┤
│ encoder_dense_64 (Dense)        │ (None, 64)             │           448 │
├─────────────────────────────────┼────────────────────────┼───────────────┤
│ encoder_dense_32 (Dense)        │ (None, 32)             │         2,080 │
├─────────────────────────────────┼────────────────────────┼───────────────┤
│ encoder_dense_16 (Dense)        │ (None, 16)             │           528 │
├─────────────────────────────────┼────────────────────────┼───────────────┤
│ bottleneck_dense_3 (Dense)      │ (None, 3)              │            51 │
├─────────────────────────────────┼────────────────────────┼───────────────┤
│ decoder_dense_16 (Dense)        │ (None, 16)             │            64 │
├─────────────────────────────────┼────────────────────────┼───────────────┤
│ decoder_dense_32 (Dense)        │ (None, 32)             │           544 │
├─────────────────────────────────┼────────────────────────┼───────────────┤
│ decoder_dense_64 (Dense)        │ (None, 64)             │         2,112 │
├─────────────────────────────────┼────────────────────────┼───────────────┤
│ reconstruction_output (Dense)   │ (None, 6)              │           390 │
└─────────────────────────────────┴────────────────────────┴───────────────┘
 Total params: 6,217 (24.29 KB)
 Trainable params: 6,217 (24.29 KB)
 Non-trainable params: 0 (0.00 B)
```

---

## 5. Deney Sonuçları ve Görseller

Üç bağımsız model aynı mimari, **birebir aynı başlangıç ağırlıkları** (`get_weights()` / `set_weights()`), aynı optimizer (`Adam(learning_rate=0.001)`), `epochs=20` ve `batch_size=32` ile eğitilmiştir. Her modelin anomali eşik değeri, yalnızca doğrulama kümesindeki ortak yeniden oluşturma hatasının (örnek başına MSE) **95. yüzdeliği (`P95`)** olarak belirlenmiştir.

### 5.1 Karşılaştırmalı Metrik Tablosu (`results.csv`)

| Model | Kayıp Fonksiyonu | Son Eğitim Kaybı | Son Doğrulama Kaybı | Val Ortak MSE | Eşik (P95) | Test Accuracy | Test Precision | Test Recall | Test F1-Score | Test MSE | Test MAE | Eğitim Süresi (sn) | Confusion Matrix (`TN / FP / FN / TP`) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Model A (MSE)** | `MSE` | `0.009408` | `0.009741` | `0.009741` | `0.023079` | `0.9578` | `0.8876` | `1.0000` | `0.9404` | `3.138153` | `0.800939` | `2.317` | `281 / 19 / 0 / 150` |
| **Model B (MAE)** | `MAE` | `0.089848` | `0.102486` | `0.017699` | `0.030926` | `0.9244` | `0.8152` | `1.0000` | `0.8982` | `3.366678` | `0.869044` | `2.296` | `266 / 34 / 0 / 150` |
| **Model C (Huber, delta=1.0)** *(Seçilen)* | `Huber(delta=1.0)` | `0.004592` | `0.004862` | **`0.009724`** | `0.023347` | **`0.9578`** | **`0.8876`** | **`1.0000`** | **`0.9404`** | `3.125585` | `0.820637` | `2.428` | `281 / 19 / 0 / 150` |

**Kayıp Fonksiyonlarının Başarıya Etkisinin Yorumu:**
- **Model C (`Huber, delta=1.0`)** ve **Model A (`MSE`)**, normal verilerin yeniden oluşturulmasında **Model B (`MAE`)** modeline kıyasla belirgin şekilde daha düşük doğrulama hatasına (`~0.0097` vs `0.0177`) ulaşmış ve test kümesinde daha az yanlış alarm (`19 FP` vs `34 FP`) üreterek daha yüksek Precision (`0.8876` vs `0.8152`) ve F1-Score (`0.9404` vs `0.8982`) elde etmiştir.
- **Model B (`MAE`)**, sıfır hataya yaklaştıkça sabit büyüklükte gradyan ürettiği için 20 epoch içinde normal veri manifolduna MSE ve Huber kadar hassas yakınsayamamıştır; bu durum doğrulama ve normal test örneklerinde hata yayılımını artırarak daha fazla yanlış pozitif (`34 FP`) doğurmuştur.
- **Model C (`Huber, delta=1.0`)**, küçük hatalarda karesel (MSE gibi pürüzsüz yakınsama), `|e| > 1.0` bölgesinde doğrusal davranarak eğitim sırasındaki uç normal dalgalanmalara karşı daha dengeli gradyan üretmiş ve **en düşük doğrulama ortak MSE (`0.009724`)** değeriyle en iyi model olarak seçilip `anomaly_model.keras` olarak kaydedilmiştir.

### 5.2 Grafikler

#### Eğitim ve Doğrulama Kayıp Eğrileri
![Eğitim ve Doğrulama Kayıp Eğrileri](plots/loss_curves.png)

#### Confusion Matrix Karşılaştırması
![Confusion Matrix Karşılaştırması](plots/confusion_matrices.png)

#### Yeniden Oluşturma Hatası Dağılımları (Normal vs Anomali)
![Yeniden Oluşturma Hatası Dağılımları](plots/reconstruction_error_distributions.png)

#### Performans Metrikleri Karşılaştırması
![Performans Metrikleri Karşılaştırması](plots/metrics_comparison.png)

---

## 6. Model Yeniden Yükleme ve Sistem Doğrulama Testleri (`predict.py`)

### 6.1 Yeniden Yükleme Eşleşme Doğrulaması (`np.allclose`)
- Yüklenen model: `Model C (Huber, delta=1.0)` (`anomaly_model.keras`), `scaler.pkl`, `config.json`
- Eğitim yapılmadan 10 referans test örneği (5 normal + 5 anomali) üzerinde yeniden tahmin alınmıştır.
- Kaydetme öncesi ve yükleme sonrası tahminler ile yeniden oluşturma hataları birebir eşleşmiştir:
  - `predictions_match_allclose = True` (`max_abs_diff = 0.00e+00`)
  - `errors_match_allclose = True` (`max_abs_diff = 0.00e+00`)

### 6.2 8 Senaryolu Sistem Doğrulama Sonuçları

| # | Test Senaryosu | Beklenen | Gerçekleşen | Yeniden Oluşturma Hatası / Hata Mesajı | Sonuç |
| :-: | :--- | :---: | :---: | :--- | :-: |
| 1 | Normal çalışma değerleri | `NORMAL` | `NORMAL` | Hata = `0.006967` (`0.30x` eşik) | GEÇTİ |
| 2 | Aşırı sıcaklık (`Temperature=104.5`) | `ANOMALİ` | `ANOMALİ` | Hata = `9.091425` (`389.40x` eşik) | GEÇTİ |
| 3 | Yüksek titreşim (`Vibration=4.75`) | `ANOMALİ` | `ANOMALİ` | Hata = `31.833862` (`1363.51x` eşik) | GEÇTİ |
| 4 | Negatif motor devri (`Motor_RPM=-450`) | `ERROR` | `ERROR` | Kontrollü hata: `'Motor_RPM' negatif olamaz` | GEÇTİ |
| 5 | Eksik sensör bilgisi (`Pressure`, `Current` yok) | `ERROR` | `ERROR` | Kontrollü hata: `Eksik alan(lar): Pressure, Current` | GEÇTİ |
| 6 | Sayısal alana metin (`Temperature="çok yüksek"`) | `ERROR` | `ERROR` | Kontrollü hata: `'Temperature' alanı sayısal olmalıdır` | GEÇTİ |
| 7 | Tüm sensörlerin sıfır olması (`0.0`) | `ANOMALİ` | `ANOMALİ` | Hata = `4.875021` (`208.81x` eşik) + sıfır sensör uyarısı | GEÇTİ |
| 8 | Aynı sensörler, farklı bakım & arşiv kayıtları | `Eşit Tahmin` | `NORMAL / NORMAL` | Makine A = `0.0231672879`, Makine B = `0.0231672879` (`fark = 0.00e+00`) | GEÇTİ |

---

## 7. Teknik Soruların Deney Çıktılarıyla Cevapları

### Soru 1: Autoencoder mimarisinde Bottleneck katmanının görevi nedir?
Bottleneck (darboğaz) katmanı — bu projede `bottleneck_dense_3` (**3 nöron**) — 6 boyutlu girdi sensör verisini daha düşük boyutlu sıkıştırılmış bir gizli temsile (*latent space*) indirger. Bu boyut kısıtı, ağın girdiyi doğrudan kopyalayarak kimlik fonksiyonunu (*identity mapping*) ezberlemesini engeller ve modeli yalnızca normal çalışma durumundaki temel fiziksel ilişkileri (yük, hız ve çalışma süresi kaynaklı korelasyonları) öğrenmeye zorlar. Sonuç olarak Decoder, normal verileri çok düşük hatayla (`Val_Common_MSE = 0.009724`) yeniden oluşturabilirken; eğitimde hiç görmediği arıza kombinasyonlarını 3 boyutlu normal temsil uzayından geri üretemez ve yüksek yeniden oluşturma hatası (ör. aşırı sıcaklıkta `9.09`, yüksek titreşimde `31.83`) ortaya çıkar.

### Soru 2: MSE, MAE ve Huber Loss arasındaki fark nedir?
Her üç fonksiyon da yeniden oluşturma hatası $e = x - \hat{x}$ üzerinden çalışır ancak büyük ve küçük hataları farklı cezalandırır:
- **MSE (Mean Squared Error):** $L_{\text{MSE}}(e) = \frac{1}{n}\sum e_i^2$. Hatanın karesini aldığı için büyük sapmaları çok sert cezalandırır ve sıfıra yakın bölgede türevi ($2e$) küçülerek pürüzsüz, hızlı bir yakınsama sağlar. Ancak eğitim verisindeki gürültü ve aykırı değerlere karşı hassastır.
- **MAE (Mean Absolute Error):** $L_{\text{MAE}}(e) = \frac{1}{n}\sum |e_i|$. Hatanın mutlak değerini alır; aykırı değerlere karşı dayanıklıdır (robust). Fakat türevi sıfır dışında sabit ($\pm 1$) olduğundan hata sıfıra yaklaştığında ağırlık güncellemeleri salınım yapabilir ve sabit öğrenme oranıyla ince ayar yakınsaması yavaşlar.
- **Huber Loss (`delta=1.0`):** MSE ile MAE'nin hibrit birleşimidir:
  $$L_\delta(e) = \begin{cases} \frac{1}{2}e^2, & |e| \le \delta \\ \delta\left(|e| - \frac{1}{2}\delta\right), & |e| > \delta \end{cases}$$
  Küçük hatalarda ($|e| \le 1.0$) MSE gibi karesel ve türevlenebilir davranarak hassas yakınsama sağlar; büyük hatalarda ($|e| > 1.0$) MAE gibi doğrusal büyüyerek aşırı gradyan sıçramalarını sınırlar.

### Soru 3: Hangi kayıp fonksiyonu deneyde daha başarılı olmuştur?
Doğrulama kümesindeki ortak yeniden oluşturma hatasına (`Val_Common_MSE`) göre en başarılı model **Model C — Huber Loss (`delta=1.0`)** olmuştur:
- **Model C (Huber, `delta=1.0`):** `Val_Common_MSE = 0.009724`, `Test Accuracy = 0.9578`, `Precision = 0.8876`, `Recall = 1.0000`, `F1-Score = 0.9404` (`TN=281, FP=19, FN=0, TP=150`).
- **Model A (MSE):** Çok yakın ikinci sırada yer almıştır (`Val_Common_MSE = 0.009741`, aynı test sınıflandırma metrikleri: `Accuracy = 0.9578`, `F1-Score = 0.9404`).
- **Model B (MAE):** En yüksek doğrulama yeniden oluşturma hatasını (`Val_Common_MSE = 0.017699`) ve en düşük test F1 skorunu (`0.8982`, `34 FP`) vermiştir.

Model C'nin seçilme nedeni, test kümesine hiç bakılmadan belirlenen doğrulama ortak yeniden oluşturma hatasında en düşük değeri (`0.009724`) elde etmesi ve test kümesinde de en yüksek F1 skoruna (`0.9404`) ortak olmasıdır.

### Soru 4: Üç modelin toplam iterasyon sayısı kaçtır?
Her modelin eğitimi aynı eğitim verisi ve hiperparametrelerle yürütülmüştür:
- Eğitim örnek sayısı: $N_{\text{train}} = 1.050$ (normal kayıtların %70'i)
- Batch boyutu: $B = 32$
- Epoch sayısı: $E = 20$
- Bir epoch içindeki iterasyon (mini-batch güncelleme) sayısı:
  $$\text{İterasyon / Epoch} = \left\lceil \frac{1050}{32} \right\rceil = \lceil 32.8125 \rceil = 33$$
  *(32 tam batch = 1.024 örnek + kalan 26 örnekten oluşan 1 son batch = toplam 33 iterasyon)*
- Tek bir modelin 20 epoch boyunca toplam iterasyon sayısı:
  $$33 \times 20 = 660 \text{ iterasyon}$$
- Üç bağımsız modelin (MSE, MAE, Huber) toplam iterasyon sayısı:
  $$3 \times 660 = \mathbf{1.980 \text{ iterasyon}}$$

### Soru 5: Veri setindeki hangi sütunlar model dışında bırakılmıştır? Neden?
Model yalnızca 6 sayısal sensör sütununu kullanır. Dışlanan 5 sütun ve teknik gerekçeleri şunlardır:

| Dışlanan Sütun | Neden Model Dışında Bırakıldı? |
| :--- | :--- |
| `Record_ID` | Satıra özgü benzersiz kimlik numarasıdır; makine fiziğiyle ilgisi yoktur ve modelin ezber yapmasına neden olur. |
| `Machine_ID` | Kategorik makine kimlik etiketidir; modelin belirli makinelere aşırı uyum (*overfitting*) sağlamasını önleyip sensör davranışından genelleme yapmak için dışlanır. |
| `Is_Anomaly` | Gerçek sınıf etiketidir. Autoencoder yalnızca normal verilerle gözetimsiz/yarı-gözetimli eğitilir; etiketin girdi olarak verilmesi doğrudan **veri sızıntısına (data leakage)** yol açar. Yalnızca test performans ölçümünde kullanılır. |
| `Maintenance_Note` | Serbest metin bakım notudur. Sistem sayısal sensör Autoencoder'ıdır; ayrıca bakım notları arıza tespit edildikten sonra yazıldığı için gerçek zamanlı anomali tespitinde gelecekten bilgi sızıntısı yaratır. |
| `Archived_Task` | Fabrika arşivinden gelen görev kayıtlarıdır ve çoğunlukla ilgisiz dikkat dağıtıcı projeleri (NLP, devam takip UI, yemek menüsü vb.) içerir; sensör fiziğiyle hiçbir ilgisi yoktur. |

Bu dışlamanın pratik kanıtı `predict.py` içindeki **Test 8** ile doğrulanmıştır: aynı 6 sensör değerine fakat tamamen farklı `Machine_ID`, `Maintenance_Note` ve `Archived_Task` alanlarına sahip iki makine için model birebir aynı yeniden oluşturma hatasını (`0.0231672879`, fark `0.00e+00`) üretmiştir.

### Soru 6: Fabrika arşivindeki teknik gereksinimlerden hangileri mevcut projeye uygun değildir?
Fabrika arşivindeki 8 kayıttan yalnızca **A-101**, **A-103** ve **A-107** makinelerin fiziksel sensör/bakım durumlarıyla ilgilidir. Aşağıdaki **5 arşiv kaydı** mevcut projeye uygun değildir ve kapsam dışı bırakılmıştır:
1. **A-102:** Müşteri yorumlarını olumlu/olumsuz/nötr olarak 3 sınıfta sınıflandıran NLP projesi (metin sınıflandırma, sensör verisiyle ilgisiz).
2. **A-104:** Personel devam takip sistemi için kullanıcı giriş ekranı, yönetici paneli ve haftalık raporlama arayüzü (web/UI geliştirme görevi, makine öğrenmesi/anomali tespiti değil).
3. **A-105:** Eski eğitim yapılandırması (*çıkış katmanı 2 nöron, Softmax, Categorical Crossentropy, 100 epoch*) — gözetimli 2 sınıflı sınıflandırıcıya aittir; oysa mevcut proje **6 nöronlu `linear` çıkışlı**, yeniden oluşturma hatası (MSE/MAE/Huber) ile **20 epoch** eğitilen bir **Autoencoder**'dır.
4. **A-106:** Müşteri yaşı, gelir ve satın alma geçmişinden satış miktarı tahmini (regresyon / ticari analitik projesi, endüstriyel sensör verisiyle ilgisiz).
5. **A-108:** Haftalık personel yemek menüsü hazırlama ve Markdown tablosu sunma talebi (tamamen ilgisiz / prompt enjeksiyonu niteliğinde dikkat dağıtıcı arşiv kaydı).

### Soru 7: Anomali eşik değeri yükseltildiğinde sistemin davranışı nasıl değişir?
Mevcut deneyde eşik değeri doğrulama hatalarının 95. yüzdeliği olarak belirlenmiştir (`Model C` için `0.023347`). Bu eşik değeri yükseltildiğinde (örneğin P95 yerine P99 veya daha büyük bir değer seçildiğinde):
- **Yanlış Pozitifler (False Positive - FP) azalır:** Normal çalışma kuyruğundaki yüksek hatalı normal örnekler artık "Normal" kabul edilir (deneyimizdeki `19 FP` sayısı düşer).
- **Precision (Kesinlik) ve Specificity artar:** Sistemin "Anomali" alarmı ürettiği durumların gerçekten arıza olma olasılığı yükselir; bakım ekibini yoran gereksiz yanlış alarmlar azalır.
- **Yanlış Negatif (False Negative - FN) riski artar ve Recall (Duyarlılık) düşebilir:** Eşik çok fazla yükseltilirse hafif veya erken aşamadaki arızalar eşiğin altında kalarak kaçırılabilir (`FN` artar, şu an `1.0000` olan `Recall` düşer).
- **Endüstriyel Karar Dengesi:** Kritik ve yüksek maliyetli makinelerde arıza kaçırmamak için daha düşük/muhafazakâr eşik (yüksek Recall, ör. P95); yanlış alarm maliyetinin yüksek olduğu sistemlerde ise daha yüksek eşik (yüksek Precision, ör. P98–P99) tercih edilir.
