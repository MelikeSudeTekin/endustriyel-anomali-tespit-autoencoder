# AI_LOG.md — Geliştirme, Sorun Giderme ve Doğrulama Günlüğü

Bu belge, **Endüstriyel Anomali Tespit Sistemi (Autoencoder)** projesinin geliştirme sürecini, kapsam kararlarını, çalışma sırasında karşılaşılan teknik sorunları ve uygulanan doğrulama yöntemlerini şeffaf biçimde kayıt altına alır.

---

## 1. Kapsam Analizi ve Arşiv Tuzaklarının Ayıklanması

Geliştirme öncesinde fabrika arşivi incelenmiş ve proje kapsamı kesin olarak sınırlandırılmıştır:

- **Kapsam İçi Kayıtlar (Makine Sensör/Bakım Bağlamı):**
  - `A-101`: Motor titreşimi yükselmesi / mekanik bağlantı kontrolü
  - `A-103`: Normal makine sıcaklığı / bakım tamamlandı
  - `A-107`: Sıcaklık ve motor akımında olağan dışı artış
- **Kapsam Dışı Tutulan Arşiv Tuzakları:**
  - `A-102` (3 sınıflı NLP müşteri yorum sınıflandırması)
  - `A-104` (Personel devam takip sistemi UI/panel/raporlama)
  - `A-105` (Eski 2 nöronlu Softmax + Categorical Crossentropy + 100 epoch yapılandırması)
  - `A-106` (Müşteri verileriyle satış tahmini)
  - `A-108` (Haftalık personel yemek menüsü Markdown tablosu)

Bu 5 kayıt yalnızca `factory_dataset.csv` içindeki `Archived_Task` sütununda gerçekçi arşiv gürültüsü olarak tutulmuş, ön işleme adımında model girdisinden tamamen dışlanmıştır.

---

## 2. Kod Üretim ve Mimari Tasarım Süreci

1. **Modüler Yapı:**
   - `train.py`: Tekrarlanabilir veri üretimi (`SEED=42`), veri sızıntısız ön işleme (`StandardScaler` yalnızca eğitim verisine fit), simetrik Autoencoder kurulumu, 3 kayıp fonksiyonu deneyi (MSE, MAE, Huber `delta=1.0`), grafik üretimi (`plots/`), en iyi model seçimi ve kayıt (`anomaly_model.keras`, `scaler.pkl`, `config.json`, `results.csv`).
   - `predict.py`: Eğitim yapmadan yeniden yükleme (`AnomalyDetector`), `np.allclose` eşleşme kontrolü, güvenli girdi doğrulama katmanı ve 8 senaryolu sistem testi (+ opsiyonel `--csv` toplu tahmin desteği).
2. **Adil Deney Tasarımı:**
   - Üç modelin kayıp fonksiyonu dışındaki tüm değişkenleri sabitlenmiştir: aynı başlangıç ağırlıkları (`template_model.get_weights()` -> `set_weights()`), her model öncesinde sıfırlanan global RNG tohumu (aynı mini-batch sıralaması), aynı optimizer (`Adam(lr=0.001)`), `epochs=20`, `batch_size=32`.
   - Karşılaştırma ve eşik belirleme için tüm modellerde ortak yeniden oluşturma hatası (örnek başına MSE) kullanılmış, eşik değeri yalnızca doğrulama kümesinin 95. yüzdeliğinden (`np.percentile(val_errors, 95)`) hesaplanmıştır.
   - En iyi model seçimi test verisine bakılmadan yalnızca `Val_Common_MSE` metriği ile yapılmıştır.

---

## 3. Karşılaşılan Sorunlar ve Uygulanan Düzeltmeler

| # | Karşılaşılan Sorun | Kök Neden | Uygulanan Düzeltme |
| :-: | :--- | :--- | :--- |
| 1 | Varsayılan Python ortamında `ModuleNotFoundError: No module named 'tensorflow'` hatası | Sistemdeki varsayılan yorumlayıcı **Python 3.15.3** sürümündeydi ve TensorFlow henüz Python 3.15 için tekerlek (wheel) sunmuyordu. | Windows Python Install Manager (`py install 3.12`) ile **Python 3.12.10** kuruldu ve tüm ML bağımlılıkları (`tensorflow 2.22.1`, `scikit-learn`, `pandas`, `matplotlib`, `seaborn`, `joblib`) bu ortama yüklendi. |
| 2 | `import tensorflow as tf` sırasında `AttributeError: 'builtin_function_or_method' object has no attribute '_tf_api_names'` hatası | `pip install` varsayılan olarak **NumPy 2.6.0** kurdu; NumPy 2.6'da `np.issubdtype` bir C builtin fonksiyonuna dönüştüğü için TensorFlow'un `tf_export` dekoratörü öznitelik atayamadı. | NumPy sürümü uyumlu **2.3.5** sürümüne sabitlendi ve gelecekte aynı hatanın yaşanmaması için `requirements.txt` dosyasına `numpy>=1.26.0,<2.5.0` kısıtı eklendi. |
| 3 | `plots/metrics_comparison.png` grafiğinde lejant kutusunun sağdaki çubuklarla kısmen çakışması | `loc="lower right"` lejant yerleşimi Model C'nin bar alanının üzerine geliyordu (görsel doğrulama sırasında fark edildi). | Y ekseni üst sınırı `1.18`'e çıkarılarak lejant `loc="upper center", ncol=4` şeklinde çubukların üstüne temiz biçimde konumlandırıldı ve tüm eğitim/test boru hattı yeniden çalıştırıldı. |

---

## 4. Doğrulama Yöntemleri ve Sonuçları

1. **Veri Seti Doğrulaması:**
   - Toplam `1.650` kayıt (`1.500` normal + `150` anomali) ve 6 sensörün tüm normal değerlerinin tanımlı alt/üst sınırlarda kaldığı çalışma zamanında doğrulandı.
2. **Mimari ve Parametre Doğrulaması:**
   - Katman bazlı manuel parametre hesabı (`448 + 2080 + 528 + 51 + 64 + 544 + 2112 + 390 = 6.217`) kod içinde `assert manual_total == model.count_params()` ile doğrulandı.
3. **Başlangıç Ağırlığı Eşitliği Doğrulaması:**
   - 3 modelin her biri derlenmeden önce şablon ağırlıklarıyla birebir eşit olduğu (`np.array_equal`) assert edildi.
4. **Veri Sızıntısı Kontrolü:**
   - Eğitim (`1.050`) ve doğrulama (`150`) kümelerinin %100 normal kayıtlardan oluştuğu, 150 anomalinin yalnızca test kümesinde (`450` kayıt) bulunduğu ve `StandardScaler`'ın sadece `X_train` ile fit edildiği doğrulandı.
5. **Kaydetme / Yeniden Yükleme Eşleşmesi (`np.allclose`):**
   - `train.py` kaydederken `config.json` içine 10 referans test örneğinin pre-save çıktılarını yazdı; `predict.py` modeli eğitim yapmadan diskten yükleyip aynı girdilerde `max_abs_diff = 0.00e+00` ile birebir eşleşme sağladı.
6. **8 Senaryolu Sistem Doğrulama Testleri (`predict.py`):**
   - Normal çalışma, aşırı sıcaklık, yüksek titreşim, negatif motor devri (kontrollü hata), eksik sensör (kontrollü hata), sayısal alana metin (kontrollü hata), tüm sensörler sıfır (anomali + uyarı) ve aynı sensörlü / farklı bakım-arşiv kayıtlı iki makine (`fark = 0.00e+00`) senaryolarının tamamı (**8/8**) başarıyla geçti.
7. **Görsel Grafik Doğrulaması:**
   - `plots/` klasöründeki 4 PNG dosyasının tamamı açılarak eksen etiketleri, lejantlar, eşik çizgisi ve okunaklılık açısından incelendi.
