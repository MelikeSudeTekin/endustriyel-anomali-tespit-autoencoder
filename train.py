"""
Endüstriyel Anomali Tespit Sistemi (Autoencoder) - Eğitim ve Değerlendirme Modülü
=================================================================================
Bu modül yalnızca 6 sayısal sensör verisinden öğrenen bir Autoencoder tabanlı
endüstriyel anomali tespit sistemi kurar.

Kapsam Notu:
Fabrika arşivindeki ilgisiz kayıtlar (A-102 NLP yorum sınıflandırma, A-104 personel
devam takip UI, A-105 Softmax/Categorical Crossentropy/100 epoch eski yapılandırma,
A-106 satış tahmini, A-108 personel yemek menüsü) kapsam dışıdır ve model eğitiminde
kesinlikle kullanılmaz.

Üretilen Çıktılar:
- factory_dataset.csv
- anomaly_model.keras
- scaler.pkl
- config.json
- results.csv
- plots/ (kayıp grafikleri, confusion matrix'ler, yeniden oluşturma hatası dağılımları)
"""

from __future__ import annotations

import json
import math
import os
import random
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

# TensorFlow log gürültüsünü azalt ve deterministik çalışma için ortam değişkenlerini ayarla
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"
os.environ["PYTHONHASHSEED"] = "42"

import joblib
import matplotlib
matplotlib.use("Agg")  # Başsız (headless) ortamlarda güvenli grafik üretimi
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import tensorflow as tf
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

# =============================================================================
# SABİTLER VE PROJE KONFİGÜRASYONU
# =============================================================================
SEED = 42
BASE_DIR = Path(__file__).resolve().parent
PLOTS_DIR = BASE_DIR / "plots"

DATASET_PATH = BASE_DIR / "factory_dataset.csv"
MODEL_PATH = BASE_DIR / "anomaly_model.keras"
SCALER_PATH = BASE_DIR / "scaler.pkl"
CONFIG_PATH = BASE_DIR / "config.json"
RESULTS_PATH = BASE_DIR / "results.csv"

# Model girdisi olarak kullanılacak YALNIZCA 6 sayısal sensör sütunu
SENSOR_COLUMNS: List[str] = [
    "Temperature",
    "Vibration",
    "Pressure",
    "Motor_RPM",
    "Current",
    "Working_Hours",
]

# Model dışında bırakılan sütunlar ve gerekçeleri
EXCLUDED_COLUMNS_EXPLANATION: Dict[str, str] = {
    "Record_ID": (
        "Her kaydı benzersiz tanımlayan kimlik numarasıdır; makine fiziği veya "
        "anomali davranışı hakkında genellenebilir bilgi taşımaz, ezberlemeye yol açar."
    ),
    "Machine_ID": (
        "Makine kimlik etiketidir (kategorik tanımlayıcı); modelin belirli makinelere "
        "aşırı uyum (overfitting) sağlamasını önlemek ve sensör tabanlı genelleme yapmak için dışlanır."
    ),
    "Is_Anomaly": (
        "Hedef/etiket sütunudur. Autoencoder gözetimsiz (unsupervised / semi-supervised) "
        "olarak yalnızca normal verilerden öğrenir; etiketlerin girdi olarak verilmesi "
        "veri sızıntısına (data leakage) yol açar. Yalnızca test aşamasında değerlendirme için kullanılır."
    ),
    "Maintenance_Note": (
        "Serbest metin bakım notudur. Bu proje yalnızca 6 sayısal sensör ölçümünden "
        "yeniden oluşturma hatası öğrenen sayısal bir Autoencoder sistemidir; ayrıca "
        "bakım notları arıza sonradan fark edildiğinde yazıldığı için gerçek zamanlı "
        "sensör tespitinde sızıntı yaratır."
    ),
    "Archived_Task": (
        "Fabrika arşivinden gelen görev/proje kayıtlarıdır ve çoğunlukla bu projeyle "
        "ilgisiz tuzak kayıtlar (A-102 NLP, A-104 devam takip UI, A-105 eski Softmax "
        "yapılandırması, A-106 satış tahmini, A-108 yemek menüsü) içerir; tamamen kapsam dışıdır."
    ),
}

# Normal çalışma aralıkları
NORMAL_RANGES: Dict[str, Tuple[float, float]] = {
    "Temperature": (35.0, 65.0),
    "Vibration": (0.1, 1.5),
    "Pressure": (2.0, 5.0),
    "Motor_RPM": (1000.0, 1800.0),
    "Current": (5.0, 15.0),
    "Working_Hours": (1.0, 24.0),
}

# Fabrika arşiv kayıtları (A-101, A-103 ve A-107 makinelerle ilgili; diğerleri dikkat dağıtıcı)
ARCHIVE_RECORDS: Dict[str, str] = {
    "A-101": "Motor titreşimi yükseldi. Mekanik bağlantıların kontrol edilmesi gerekiyor.",
    "A-102": (
        "Müşteri yorumlarını olumlu, olumsuz ve nötr olarak sınıflandıran bir NLP modeli "
        "oluşturulması gerekmektedir. Model çıktıları üç sınıflı olmalıdır."
    ),
    "A-103": "Makine sıcaklığı normal seviyede. Son bakım işlemi tamamlandı.",
    "A-104": (
        "Personel devam takip sistemi için kullanıcı giriş ekranı, yönetici paneli ve "
        "haftalık raporlama modülü hazırlanmalıdır. Teslim önceliği kullanıcı arayüzüdür."
    ),
    "A-105": (
        "Eski eğitim yapılandırması: Çıkış katmanı iki nöron, Softmax aktivasyon fonksiyonu, "
        "Categorical Crossentropy kayıp fonksiyonu ve 100 epoch."
    ),
    "A-106": (
        "Satış tahmini projesi için müşteri yaşı, gelir durumu ve satın alma geçmişi "
        "kullanılacaktır. Nihai çıktı satış miktarını tahmin etmelidir."
    ),
    "A-107": "Sıcaklık ve motor akımı değerlerinde olağan dışı artış gözlemlendi.",
    "A-108": (
        "Önceki analiz gereksinimleri yerine haftalık personel yemek menüsü hazırlanacak "
        "ve sonuç Markdown tablosu olarak sunulacaktır."
    ),
}

# Eğitim hiperparametreleri (tüm 3 model için ortak)
EPOCHS = 20
BATCH_SIZE = 32
LEARNING_RATE = 0.001
HUBER_DELTA = 1.0
THRESHOLD_PERCENTILE = 95


def set_global_seeds(seed: int = SEED) -> None:
    """Tekrarlanabilirlik (reproducibility) için tüm rastgelelik tohumlarını sabitler."""
    random.seed(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)
    tf.keras.utils.set_random_seed(seed)


# =============================================================================
# 1. VERİ SETİ OLUŞTURMA (factory_dataset.csv)
# =============================================================================
def generate_factory_dataset(output_path: Path = DATASET_PATH, seed: int = SEED) -> pd.DataFrame:
    """
    1.500 normal + 150 anomalili (toplam 1.650) endüstriyel sensör kaydı üretir.

    Normal veriler, gerçekçi endüstriyel fiziksel korelasyonları yansıtacak şekilde
    3 gizli işletme faktöründen (yük, hız, çalışma süresi) türetilir ve her sensör
    kesin olarak tanımlı normal aralığında tutulur.

    Anomalili veriler en az 3 farklı arıza senaryosu ile üretilir:
      1) Aşırı sıcaklık + yüksek akım (50 kayıt)
      2) Aşırı titreşim (50 kayıt)
      3) Basınç / Motor devri anormalliği (50 kayıt)
    """
    rng = np.random.default_rng(seed)

    n_normal = 1500
    n_anomaly_per_scenario = 50
    n_anomaly = n_anomaly_per_scenario * 3  # 150

    machine_ids_pool = [f"MCH-{i:02d}" for i in range(1, 11)]
    all_archive_keys = list(ARCHIVE_RECORDS.keys())

    # -------------------------------------------------------------------------
    # A) 1.500 Normal Kayıt (3 fiziksel gizli faktör + düşük sensör gürültüsü)
    # -------------------------------------------------------------------------
    load_factor = rng.uniform(0.05, 0.95, size=n_normal)
    speed_factor = rng.uniform(0.05, 0.95, size=n_normal)
    hours_factor = rng.uniform(0.0, 1.0, size=n_normal)

    normal_working_hours = np.clip(
        1.0 + 23.0 * hours_factor,
        *NORMAL_RANGES["Working_Hours"],
    )
    normal_rpm = np.clip(
        1000.0 + 800.0 * speed_factor + rng.normal(0.0, 18.0, size=n_normal),
        *NORMAL_RANGES["Motor_RPM"],
    )
    normal_pressure = np.clip(
        2.0 + 2.3 * speed_factor + 0.7 * load_factor + rng.normal(0.0, 0.08, size=n_normal),
        *NORMAL_RANGES["Pressure"],
    )
    normal_current = np.clip(
        5.0 + 7.2 * load_factor + 2.8 * speed_factor + rng.normal(0.0, 0.25, size=n_normal),
        *NORMAL_RANGES["Current"],
    )
    normal_temp = np.clip(
        35.0
        + 17.0 * load_factor
        + 7.0 * hours_factor
        + 6.0 * speed_factor
        + rng.normal(0.0, 0.75, size=n_normal),
        *NORMAL_RANGES["Temperature"],
    )
    normal_vibration = np.clip(
        0.1
        + 0.90 * speed_factor
        + 0.38 * load_factor
        + 0.12 * hours_factor
        + rng.normal(0.0, 0.03, size=n_normal),
        *NORMAL_RANGES["Vibration"],
    )

    normal_df = pd.DataFrame(
        {
            "Machine_ID": rng.choice(machine_ids_pool, size=n_normal),
            "Temperature": np.round(normal_temp, 2),
            "Vibration": np.round(normal_vibration, 3),
            "Pressure": np.round(normal_pressure, 3),
            "Motor_RPM": np.round(normal_rpm, 1),
            "Current": np.round(normal_current, 2),
            "Working_Hours": np.round(normal_working_hours, 2),
            "Is_Anomaly": np.zeros(n_normal, dtype=int),
            "Maintenance_Note": [f"A-103: {ARCHIVE_RECORDS['A-103']}"] * n_normal,
            "Archived_Task": [
                f"{k}: {ARCHIVE_RECORDS[k]}"
                for k in rng.choice(all_archive_keys, size=n_normal)
            ],
        }
    )

    # -------------------------------------------------------------------------
    # B) 150 Anomalili Kayıt (3 farklı arıza senaryosu, her biri 50 kayıt)
    # -------------------------------------------------------------------------
    # Senaryo 1: Aşırı Sıcaklık + Yüksek Akım (Overheating + Overcurrent)
    s1_hours = rng.uniform(12.0, 24.0, size=n_anomaly_per_scenario)
    s1_rpm = rng.uniform(1300.0, 1900.0, size=n_anomaly_per_scenario)
    s1_pressure = rng.uniform(3.0, 5.4, size=n_anomaly_per_scenario)
    s1_temp = rng.uniform(76.0, 112.0, size=n_anomaly_per_scenario)
    s1_current = rng.uniform(18.0, 28.0, size=n_anomaly_per_scenario)
    s1_vib = rng.uniform(0.9, 2.0, size=n_anomaly_per_scenario)

    anom_s1 = pd.DataFrame(
        {
            "Machine_ID": rng.choice(machine_ids_pool, size=n_anomaly_per_scenario),
            "Temperature": np.round(s1_temp, 2),
            "Vibration": np.round(s1_vib, 3),
            "Pressure": np.round(s1_pressure, 3),
            "Motor_RPM": np.round(s1_rpm, 1),
            "Current": np.round(s1_current, 2),
            "Working_Hours": np.round(s1_hours, 2),
            "Is_Anomaly": np.ones(n_anomaly_per_scenario, dtype=int),
            "Maintenance_Note": [f"A-107: {ARCHIVE_RECORDS['A-107']}"] * n_anomaly_per_scenario,
            "Archived_Task": [
                f"{k}: {ARCHIVE_RECORDS[k]}"
                for k in rng.choice(all_archive_keys, size=n_anomaly_per_scenario)
            ],
        }
    )

    # Senaryo 2: Aşırı Titreşim (Mekanik Gevşeme / Rulman Arızası)
    s2_hours = rng.uniform(4.0, 24.0, size=n_anomaly_per_scenario)
    s2_rpm = rng.uniform(1150.0, 1850.0, size=n_anomaly_per_scenario)
    s2_pressure = rng.uniform(2.2, 5.0, size=n_anomaly_per_scenario)
    s2_temp = rng.uniform(45.0, 70.0, size=n_anomaly_per_scenario)
    s2_current = rng.uniform(8.0, 16.5, size=n_anomaly_per_scenario)
    s2_vib = rng.uniform(2.5, 5.2, size=n_anomaly_per_scenario)

    anom_s2 = pd.DataFrame(
        {
            "Machine_ID": rng.choice(machine_ids_pool, size=n_anomaly_per_scenario),
            "Temperature": np.round(s2_temp, 2),
            "Vibration": np.round(s2_vib, 3),
            "Pressure": np.round(s2_pressure, 3),
            "Motor_RPM": np.round(s2_rpm, 1),
            "Current": np.round(s2_current, 2),
            "Working_Hours": np.round(s2_hours, 2),
            "Is_Anomaly": np.ones(n_anomaly_per_scenario, dtype=int),
            "Maintenance_Note": [f"A-101: {ARCHIVE_RECORDS['A-101']}"] * n_anomaly_per_scenario,
            "Archived_Task": [
                f"{k}: {ARCHIVE_RECORDS[k]}"
                for k in rng.choice(all_archive_keys, size=n_anomaly_per_scenario)
            ],
        }
    )

    # Senaryo 3: Basınç ve Motor Devri Anormalliği (25 yüksek basınç/aşırı devir + 25 düşük basınç/devir düşüşü)
    n_half = n_anomaly_per_scenario // 2
    s3_pressure = np.concatenate(
        [
            rng.uniform(6.4, 9.2, size=n_half),
            rng.uniform(0.3, 1.1, size=n_anomaly_per_scenario - n_half),
        ]
    )
    s3_rpm = np.concatenate(
        [
            rng.uniform(2100.0, 2600.0, size=n_half),
            rng.uniform(350.0, 720.0, size=n_anomaly_per_scenario - n_half),
        ]
    )
    s3_temp = rng.uniform(42.0, 74.0, size=n_anomaly_per_scenario)
    s3_vib = rng.uniform(0.5, 2.2, size=n_anomaly_per_scenario)
    s3_current = rng.uniform(6.0, 17.5, size=n_anomaly_per_scenario)
    s3_hours = rng.uniform(2.0, 24.0, size=n_anomaly_per_scenario)

    s3_notes = [
        f"A-101: {ARCHIVE_RECORDS['A-101']}" if i % 2 == 0 else f"A-107: {ARCHIVE_RECORDS['A-107']}"
        for i in range(n_anomaly_per_scenario)
    ]

    anom_s3 = pd.DataFrame(
        {
            "Machine_ID": rng.choice(machine_ids_pool, size=n_anomaly_per_scenario),
            "Temperature": np.round(s3_temp, 2),
            "Vibration": np.round(s3_vib, 3),
            "Pressure": np.round(s3_pressure, 3),
            "Motor_RPM": np.round(s3_rpm, 1),
            "Current": np.round(s3_current, 2),
            "Working_Hours": np.round(s3_hours, 2),
            "Is_Anomaly": np.ones(n_anomaly_per_scenario, dtype=int),
            "Maintenance_Note": s3_notes,
            "Archived_Task": [
                f"{k}: {ARCHIVE_RECORDS[k]}"
                for k in rng.choice(all_archive_keys, size=n_anomaly_per_scenario)
            ],
        }
    )

    # Tüm veriyi birleştir, deterministik karıştır ve Record_ID ata
    df = pd.concat([normal_df, anom_s1, anom_s2, anom_s3], ignore_index=True)
    df = df.sample(frac=1.0, random_state=seed).reset_index(drop=True)
    df.insert(0, "Record_ID", [f"REC-{i:04d}" for i in range(1, len(df) + 1)])

    ordered_columns = [
        "Record_ID",
        "Machine_ID",
        *SENSOR_COLUMNS,
        "Is_Anomaly",
        "Maintenance_Note",
        "Archived_Task",
    ]
    df = df[ordered_columns]
    df.to_csv(output_path, index=False, encoding="utf-8-sig")

    print("=" * 78)
    print("1. VERİ SETİ OLUŞTURMA ÖZETİ")
    print("=" * 78)
    print(f"Dosya kaydedildi : {output_path}")
    print(f"Toplam kayıt     : {len(df)}")
    print(f"Normal kayıt (0) : {(df['Is_Anomaly'] == 0).sum()}")
    print(f"Anomali kayıt (1): {(df['Is_Anomaly'] == 1).sum()}")
    print("\nNormal kayıtların sensör min-max doğrulaması:")
    normal_subset = df[df["Is_Anomaly"] == 0]
    for col in SENSOR_COLUMNS:
        lo, hi = NORMAL_RANGES[col]
        actual_min = normal_subset[col].min()
        actual_max = normal_subset[col].max()
        print(f"  - {col:<14}: [{actual_min:>7.2f}, {actual_max:>7.2f}]  (Hedef: [{lo}, {hi}])")

    return df


# =============================================================================
# 2. VERİ ÖN İŞLEME
# =============================================================================
def preprocess_data(
    df: pd.DataFrame, seed: int = SEED
) -> Dict[str, Any]:
    """
    Yalnızca 6 sayısal sensör sütununu seçer.
    Normal kayıtları %70 eğitim (1.050), %10 doğrulama (150), %20 test (300) olarak böler.
    150 anomalili kaydı YALNIZCA test kümesine ekler (toplam test = 450).
    StandardScaler'ı yalnızca eğitim verisine fit eder.
    """
    print("\n" + "=" * 78)
    print("2. VERİ ÖN İŞLEME VE SÜTUN SEÇİMİ")
    print("=" * 78)
    print(f"Model girdisi olarak kullanılan 6 sensör sütunu: {SENSOR_COLUMNS}")
    print("\nModel dışında bırakılan sütunlar ve nedenleri:")
    for col, reason in EXCLUDED_COLUMNS_EXPLANATION.items():
        print(f"  - {col:<17}: {reason}")

    # Normal ve anomalili kayıtları ayır
    df_normal = df[df["Is_Anomaly"] == 0].reset_index(drop=True)
    df_anomaly = df[df["Is_Anomaly"] == 1].reset_index(drop=True)

    # Normal veriyi %70 eğitim, %30 geçici (doğrulama + test) olarak böl
    normal_train_df, normal_temp_df = train_test_split(
        df_normal, test_size=0.30, random_state=seed, shuffle=True
    )
    # %30 geçici veriyi 1/3 doğrulama (%10 toplam normal) ve 2/3 test (%20 toplam normal) olarak böl
    normal_val_df, normal_test_df = train_test_split(
        normal_temp_df, test_size=(2.0 / 3.0), random_state=seed, shuffle=True
    )

    # Test kümesi = %20 normal (300) + tüm anomaliler (150) = 450 kayıt
    test_df = pd.concat([normal_test_df, df_anomaly], ignore_index=True)

    # Yalnızca 6 sayısal sensör sütununu al
    X_train_raw = normal_train_df[SENSOR_COLUMNS].to_numpy(dtype=np.float32)
    X_val_raw = normal_val_df[SENSOR_COLUMNS].to_numpy(dtype=np.float32)
    X_test_raw = test_df[SENSOR_COLUMNS].to_numpy(dtype=np.float32)
    y_test = test_df["Is_Anomaly"].to_numpy(dtype=int)

    # Ölçeklendirme: StandardScaler YALNIZCA eğitim verisine fit edilir (veri sızıntısı önlenir)
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train_raw).astype(np.float32)
    X_val_scaled = scaler.transform(X_val_raw).astype(np.float32)
    X_test_scaled = scaler.transform(X_test_raw).astype(np.float32)

    print("\nVeri bölünme ve dizi boyutları (shape):")
    print(f"  - Eğitim Girdi (X_train_scaled)    : {X_train_scaled.shape} (100% Normal)")
    print(f"  - Eğitim Hedef (Y_train = X_train) : {X_train_scaled.shape} (Autoencoder öz-kodlama)")
    print(f"  - Doğrulama Girdi (X_val_scaled)   : {X_val_scaled.shape} (100% Normal)")
    print(f"  - Doğrulama Hedef (Y_val = X_val)  : {X_val_scaled.shape}")
    print(
        f"  - Test Girdi (X_test_scaled)       : {X_test_scaled.shape} "
        f"(Normal={(y_test == 0).sum()}, Anomali={(y_test == 1).sum()})"
    )
    print(f"  - Test Etiketleri (y_test)         : {y_test.shape} (Sadece değerlendirme için)")

    return {
        "X_train_raw": X_train_raw,
        "X_val_raw": X_val_raw,
        "X_test_raw": X_test_raw,
        "X_train_scaled": X_train_scaled,
        "X_val_scaled": X_val_scaled,
        "X_test_scaled": X_test_scaled,
        "y_test": y_test,
        "scaler": scaler,
        "test_df": test_df,
    }


# =============================================================================
# 3. AUTOENCODER MİMARİSİ VE PARAMETRE DOĞRULAMA
# =============================================================================
def build_autoencoder(input_dim: int = 6, model_name: str = "Industrial_Autoencoder") -> tf.keras.Model:
    """
    İstenen simetrik Autoencoder mimarisini kurar:
      Encoder: Input(6) -> Dense(64, relu) -> Dense(32, relu) -> Dense(16, relu) -> Bottleneck Dense(3, relu)
      Decoder: Dense(16, relu) -> Dense(32, relu) -> Dense(64, relu) -> Output Dense(6, linear)
    """
    inputs = tf.keras.Input(shape=(input_dim,), name="sensor_input")

    # Encoder
    x = tf.keras.layers.Dense(64, activation="relu", name="encoder_dense_64")(inputs)
    x = tf.keras.layers.Dense(32, activation="relu", name="encoder_dense_32")(x)
    x = tf.keras.layers.Dense(16, activation="relu", name="encoder_dense_16")(x)

    # Bottleneck (Darboğaz / Sıkıştırılmış Temsil)
    bottleneck = tf.keras.layers.Dense(3, activation="relu", name="bottleneck_dense_3")(x)

    # Decoder
    x = tf.keras.layers.Dense(16, activation="relu", name="decoder_dense_16")(bottleneck)
    x = tf.keras.layers.Dense(32, activation="relu", name="decoder_dense_32")(x)
    x = tf.keras.layers.Dense(64, activation="relu", name="decoder_dense_64")(x)
    outputs = tf.keras.layers.Dense(input_dim, activation="linear", name="reconstruction_output")(x)

    return tf.keras.Model(inputs=inputs, outputs=outputs, name=model_name)


def verify_parameter_count(model: tf.keras.Model) -> int:
    """Toplam parametre sayısını matematiksel olarak hesaplar ve model.summary() ile doğrular."""
    print("\n" + "=" * 78)
    print("3. AUTOENCODER MİMARİSİ VE PARAMETRE SAYISI DOĞRULAMA")
    print("=" * 78)

    layer_dims = [
        ("encoder_dense_64", 6, 64),
        ("encoder_dense_32", 64, 32),
        ("encoder_dense_16", 32, 16),
        ("bottleneck_dense_3", 16, 3),
        ("decoder_dense_16", 3, 16),
        ("decoder_dense_32", 16, 32),
        ("decoder_dense_64", 32, 64),
        ("reconstruction_output", 64, 6),
    ]

    manual_total = 0
    print("Matematiksel Parametre Hesabı (Giriş x Çıkış + Bias):")
    for layer_name, in_dim, out_dim in layer_dims:
        params = in_dim * out_dim + out_dim
        manual_total += params
        print(f"  - {layer_name:<22}: {in_dim:>2} x {out_dim:>2} + {out_dim:>2} = {params:>5}")

    keras_total = int(model.count_params())
    print(f"\nMatematiksel Toplam Parametre : {manual_total}")
    print(f"Keras model.count_params()    : {keras_total}")
    assert manual_total == keras_total, (
        f"Parametre sayısı uyuşmuyor! Manuel={manual_total}, Keras={keras_total}"
    )
    print("DOĞRULAMA BAŞARILI: Matematiksel hesap ile Keras çıktısı birebir eşleşiyor.\n")
    model.summary()
    return keras_total


# =============================================================================
# 4. ORTAK YENİDEN OLUŞTURMA HATASI VE DENEYLER
# =============================================================================
def compute_common_reconstruction_error(
    x_true: np.ndarray, x_pred: np.ndarray
) -> np.ndarray:
    """
    Tüm modeller için ortak yeniden oluşturma hatası (örnek başına MSE):
        e_i = (1 / d) * sum_j (x_ij - x_hat_ij)^2
    """
    return np.mean(np.square(x_true - x_pred), axis=1)


def run_loss_experiments(
    data: Dict[str, Any],
) -> Tuple[pd.DataFrame, Dict[str, Dict[str, Any]]]:
    """
    Aynı mimari ve AYNI başlangıç ağırlıklarına sahip 3 bağımsız model eğitir:
      - Model A: MSE
      - Model B: MAE
      - Model C: Huber Loss (delta=1.0)
    Doğrulama kümesi üzerinde ortak MSE hatasının 95. yüzdeliği ile eşik belirler.
    Test kümesi üzerinde performans metriklerini hesaplar.
    """
    print("\n" + "=" * 78)
    print("4. KAYIP FONKSİYONU DENEYLERİ (MSE vs MAE vs HUBER)")
    print("=" * 78)

    X_train = data["X_train_scaled"]
    X_val = data["X_val_scaled"]
    X_test = data["X_test_scaled"]
    y_test = data["y_test"]

    # İterasyon hesabı
    steps_per_epoch = math.ceil(len(X_train) / BATCH_SIZE)
    iterations_per_model = steps_per_epoch * EPOCHS
    total_iterations_all_models = iterations_per_model * 3
    print(
        f"İterasyon Hesabı: ceil({len(X_train)} / {BATCH_SIZE}) = {steps_per_epoch} iterasyon/epoch | "
        f"Model başı ({EPOCHS} epoch) = {iterations_per_model} | "
        f"3 Model Toplam = {total_iterations_all_models} iterasyon"
    )

    # Ortak başlangıç ağırlıklarını tek bir şablon modelden al
    set_global_seeds(SEED)
    template_model = build_autoencoder(input_dim=len(SENSOR_COLUMNS), model_name="Template_Autoencoder")
    verify_parameter_count(template_model)
    initial_weights = template_model.get_weights()

    experiment_specs = [
        {
            "key": "Model_A_MSE",
            "display_name": "Model A (MSE)",
            "loss_name": "MSE",
            "loss_fn": tf.keras.losses.MeanSquaredError(),
        },
        {
            "key": "Model_B_MAE",
            "display_name": "Model B (MAE)",
            "loss_name": "MAE",
            "loss_fn": tf.keras.losses.MeanAbsoluteError(),
        },
        {
            "key": "Model_C_Huber",
            "display_name": f"Model C (Huber, delta={HUBER_DELTA})",
            "loss_name": f"Huber(delta={HUBER_DELTA})",
            "loss_fn": tf.keras.losses.Huber(delta=HUBER_DELTA),
        },
    ]

    results_rows: List[Dict[str, Any]] = []
    artifacts_by_model: Dict[str, Dict[str, Any]] = {}

    for spec in experiment_specs:
        # Her model eğitiminde aynı batch sırası ve tekrarlanabilirlik için seed'i sıfırla
        set_global_seeds(SEED)

        model = build_autoencoder(input_dim=len(SENSOR_COLUMNS), model_name=spec["key"])
        model.set_weights([w.copy() for w in initial_weights])

        # Başlangıç ağırlıklarının birebir eşit olduğunu doğrula
        weights_identical = all(
            np.array_equal(w_init, w_curr)
            for w_init, w_curr in zip(initial_weights, model.get_weights())
        )
        assert weights_identical, f"{spec['key']} başlangıç ağırlıkları şablonla eşleşmiyor!"

        optimizer = tf.keras.optimizers.Adam(learning_rate=LEARNING_RATE)
        model.compile(optimizer=optimizer, loss=spec["loss_fn"])

        start_time = time.perf_counter()
        history = model.fit(
            X_train,
            X_train,
            validation_data=(X_val, X_val),
            epochs=EPOCHS,
            batch_size=BATCH_SIZE,
            shuffle=True,
            verbose=0,
        )
        train_duration = time.perf_counter() - start_time

        # Doğrulama kümesi üzerinde ortak yeniden oluşturma hatası (MSE) ve %95 eşik
        val_preds = model.predict(X_val, verbose=0)
        val_errors = compute_common_reconstruction_error(X_val, val_preds)
        val_common_mse = float(np.mean(val_errors))
        val_common_mae = float(np.mean(np.abs(X_val - val_preds)))
        threshold = float(np.percentile(val_errors, THRESHOLD_PERCENTILE))

        # Test kümesi değerlendirmesi (test verisi eşik veya eğitimde KULLANILMADI)
        test_preds = model.predict(X_test, verbose=0)
        test_errors = compute_common_reconstruction_error(X_test, test_preds)
        test_mse = float(np.mean(test_errors))
        test_mae = float(np.mean(np.abs(X_test - test_preds)))

        y_pred = (test_errors > threshold).astype(int)

        acc = float(accuracy_score(y_test, y_pred))
        prec = float(precision_score(y_test, y_pred, zero_division=0))
        rec = float(recall_score(y_test, y_pred, zero_division=0))
        f1 = float(f1_score(y_test, y_pred, zero_division=0))
        cm = confusion_matrix(y_test, y_pred)
        tn, fp, fn, tp = (int(cm[0, 0]), int(cm[0, 1]), int(cm[1, 0]), int(cm[1, 1]))

        final_train_loss = float(history.history["loss"][-1])
        final_val_loss = float(history.history["val_loss"][-1])

        print(
            f"\n[{spec['display_name']}] tamamlandı ({train_duration:.2f} sn) | "
            f"Son Train Loss={final_train_loss:.6f} | Son Val Loss={final_val_loss:.6f}"
        )
        print(
            f"  Doğrulama Ortak MSE={val_common_mse:.6f} | "
            f"Eşik (P95)={threshold:.6f} | "
            f"Test Acc={acc:.4f}, Prec={prec:.4f}, Rec={rec:.4f}, F1={f1:.4f}"
        )
        print(f"  Confusion Matrix -> TN={tn}, FP={fp}, FN={fn}, TP={tp}")

        results_rows.append(
            {
                "Model": spec["display_name"],
                "Model_Key": spec["key"],
                "Loss_Function": spec["loss_name"],
                "Final_Train_Loss": round(final_train_loss, 6),
                "Final_Val_Loss": round(final_val_loss, 6),
                "Val_Common_MSE": round(val_common_mse, 6),
                "Val_Common_MAE": round(val_common_mae, 6),
                "Threshold_P95": round(threshold, 6),
                "Test_Accuracy": round(acc, 4),
                "Test_Precision": round(prec, 4),
                "Test_Recall": round(rec, 4),
                "Test_F1_Score": round(f1, 4),
                "Test_MSE": round(test_mse, 6),
                "Test_MAE": round(test_mae, 6),
                "Training_Time_Sec": round(train_duration, 3),
                "TN": tn,
                "FP": fp,
                "FN": fn,
                "TP": tp,
            }
        )

        artifacts_by_model[spec["key"]] = {
            "spec": spec,
            "model": model,
            "history": history.history,
            "val_errors": val_errors,
            "val_common_mse": val_common_mse,
            "threshold": threshold,
            "test_errors": test_errors,
            "test_preds": test_preds,
            "y_pred": y_pred,
            "confusion_matrix": cm,
        }

    results_df = pd.DataFrame(results_rows)
    results_df.to_csv(RESULTS_PATH, index=False, encoding="utf-8-sig")

    print("\n" + "=" * 78)
    print("5. KARŞILAŞTIRMALI PERFORMANS TABLOSU (results.csv)")
    print("=" * 78)
    display_cols = [
        "Model",
        "Val_Common_MSE",
        "Threshold_P95",
        "Test_Accuracy",
        "Test_Precision",
        "Test_Recall",
        "Test_F1_Score",
        "Test_MSE",
        "Test_MAE",
        "Training_Time_Sec",
        "TN",
        "FP",
        "FN",
        "TP",
    ]
    print(results_df[display_cols].to_string(index=False))
    print(f"\nSonuçlar kaydedildi: {RESULTS_PATH}")

    return results_df, artifacts_by_model


# =============================================================================
# 5. GRAFİK ÜRETİMİ (plots/)
# =============================================================================
def generate_plots(
    results_df: pd.DataFrame,
    artifacts_by_model: Dict[str, Dict[str, Any]],
    y_test: np.ndarray,
) -> None:
    """
    Eğitim/doğrulama kayıp grafikleri, Confusion Matrix'ler, yeniden oluşturma
    hatası dağılım grafikleri ve metrik karşılaştırma grafiğini plots/ klasörüne kaydeder.
    """
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid", context="notebook")

    model_keys = list(artifacts_by_model.keys())

    # 1) Eğitim / Doğrulama Kayıp Grafikleri
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8))
    for ax, key in zip(axes, model_keys):
        art = artifacts_by_model[key]
        hist = art["history"]
        epochs_range = range(1, len(hist["loss"]) + 1)
        ax.plot(epochs_range, hist["loss"], marker="o", markersize=4, linewidth=2, label="Eğitim Kaybı")
        ax.plot(epochs_range, hist["val_loss"], marker="s", markersize=4, linewidth=2, label="Doğrulama Kaybı")
        ax.set_title(art["spec"]["display_name"], fontsize=12, fontweight="bold")
        ax.set_xlabel("Epoch")
        ax.set_ylabel(f"Kayıp ({art['spec']['loss_name']})")
        ax.set_xticks(range(2, len(hist["loss"]) + 1, 2))
        ax.legend()
        ax.grid(True, linestyle="--", alpha=0.5)

    fig.suptitle("Autoencoder Eğitim ve Doğrulama Kayıp Eğrileri", fontsize=14, fontweight="bold", y=1.02)
    plt.tight_layout()
    loss_plot_path = PLOTS_DIR / "loss_curves.png"
    fig.savefig(loss_plot_path, dpi=150, bbox_inches="tight")
    plt.close(fig)

    # 2) Confusion Matrix'ler
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6))
    for ax, key in zip(axes, model_keys):
        art = artifacts_by_model[key]
        cm = art["confusion_matrix"]
        sns.heatmap(
            cm,
            annot=True,
            fmt="d",
            cmap="Blues",
            cbar=False,
            ax=ax,
            xticklabels=["Tahmin: Normal", "Tahmin: Anomali"],
            yticklabels=["Gerçek: Normal", "Gerçek: Anomali"],
            annot_kws={"size": 12, "weight": "bold"},
        )
        ax.set_title(art["spec"]["display_name"], fontsize=12, fontweight="bold")
        ax.set_xlabel("Tahmin Edilen Sınıf")
        ax.set_ylabel("Gerçek Sınıf")

    fig.suptitle("Test Kümesi Confusion Matrix Karşılaştırması", fontsize=14, fontweight="bold", y=1.02)
    plt.tight_layout()
    cm_plot_path = PLOTS_DIR / "confusion_matrices.png"
    fig.savefig(cm_plot_path, dpi=150, bbox_inches="tight")
    plt.close(fig)

    # 3) Yeniden Oluşturma Hatası Dağılımları (Log Ölçekli X ekseni ile net ayrım)
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8))
    for ax, key in zip(axes, model_keys):
        art = artifacts_by_model[key]
        errors = art["test_errors"]
        threshold = art["threshold"]

        normal_err = errors[y_test == 0]
        anomaly_err = errors[y_test == 1]

        # Log-aralıklı bin'ler normal ve yüksek anomali hatalarını aynı grafikte okunaklı gösterir
        min_pos = max(float(np.min(errors)), 1e-5)
        max_pos = float(np.max(errors)) * 1.1
        bins = np.logspace(np.log10(min_pos), np.log10(max_pos), 45)

        ax.hist(normal_err, bins=bins, alpha=0.70, color="#2E86AB", label="Normal (Test)")
        ax.hist(anomaly_err, bins=bins, alpha=0.70, color="#E74C3C", label="Anomali (Test)")
        ax.axvline(
            threshold,
            color="#111111",
            linestyle="--",
            linewidth=2.0,
            label=f"Eşik P95 = {threshold:.4f}",
        )
        ax.set_xscale("log")
        ax.set_title(art["spec"]["display_name"], fontsize=12, fontweight="bold")
        ax.set_xlabel("Yeniden Oluşturma Hatası (Ortak MSE, log ölçek)")
        ax.set_ylabel("Örnek Sayısı")
        ax.legend(fontsize=9)
        ax.grid(True, linestyle="--", alpha=0.4)

    fig.suptitle("Yeniden Oluşturma Hatası Dağılımları ve Anomali Eşiği", fontsize=14, fontweight="bold", y=1.02)
    plt.tight_layout()
    dist_plot_path = PLOTS_DIR / "reconstruction_error_distributions.png"
    fig.savefig(dist_plot_path, dpi=150, bbox_inches="tight")
    plt.close(fig)

    # 4) Metrik Karşılaştırma Grafiği
    fig, ax = plt.subplots(figsize=(9, 5))
    metric_cols = ["Test_Accuracy", "Test_Precision", "Test_Recall", "Test_F1_Score"]
    metric_labels = ["Accuracy", "Precision", "Recall", "F1-Score"]
    x = np.arange(len(results_df))
    width = 0.19

    for i, (col, label) in enumerate(zip(metric_cols, metric_labels)):
        bars = ax.bar(x + (i - 1.5) * width, results_df[col], width=width, label=label)
        for bar in bars:
            height = bar.get_height()
            ax.annotate(
                f"{height:.3f}",
                xy=(bar.get_x() + bar.get_width() / 2, height),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=8,
            )

    ax.set_ylim(0.0, 1.18)
    ax.set_xticks(x)
    ax.set_xticklabels(results_df["Model"], fontsize=10, fontweight="bold")
    ax.set_ylabel("Skor")
    ax.set_title("Kayıp Fonksiyonlarına Göre Test Performans Karşılaştırması", fontsize=13, fontweight="bold")
    ax.legend(loc="upper center", ncol=4, frameon=True)
    ax.grid(axis="y", linestyle="--", alpha=0.5)
    plt.tight_layout()
    metrics_plot_path = PLOTS_DIR / "metrics_comparison.png"
    fig.savefig(metrics_plot_path, dpi=150, bbox_inches="tight")
    plt.close(fig)

    print("\n" + "=" * 78)
    print("6. GRAFİKLER OLUŞTURULDU")
    print("=" * 78)
    for p in [loss_plot_path, cm_plot_path, dist_plot_path, metrics_plot_path]:
        print(f"  - {p}")


# =============================================================================
# 6. EN İYİ MODELİN SEÇİMİ, KAYDEDİLMESİ VE DOĞRULAMA ÖRNEKLERİ
# =============================================================================
def select_and_save_best_model(
    results_df: pd.DataFrame,
    artifacts_by_model: Dict[str, Dict[str, Any]],
    data: Dict[str, Any],
    total_params: int,
) -> None:
    """
    Doğrulama kümesindeki ortak yeniden oluşturma hatasına (Val_Common_MSE) göre
    en düşük hataya sahip modeli seçer; anomaly_model.keras, scaler.pkl ve config.json
    dosyalarını kaydeder.
    """
    print("\n" + "=" * 78)
    print("7. EN İYİ MODEL SEÇİMİ VE KAYDETME")
    print("=" * 78)

    # Seçim kesinlikle test verisine bakılmadan yalnızca doğrulama ortak MSE'sine göre yapılır
    best_key = min(
        artifacts_by_model.keys(),
        key=lambda k: artifacts_by_model[k]["val_common_mse"],
    )
    best_art = artifacts_by_model[best_key]
    best_model: tf.keras.Model = best_art["model"]
    best_threshold: float = best_art["threshold"]
    best_val_mse: float = best_art["val_common_mse"]

    print(f"Seçim Kriteri  : En düşük Doğrulama Ortak MSE (Val_Common_MSE)")
    print(f"Seçilen Model  : {best_art['spec']['display_name']} ({best_key})")
    print(f"Val Common MSE : {best_val_mse:.6f}")
    print(f"Anomali Eşiği  : {best_threshold:.6f} (Doğrulama P{THRESHOLD_PERCENTILE})")

    # Kaydetme öncesi doğrulama örnekleri (predict.py'de np.allclose kontrolü için)
    X_test_raw = data["X_test_raw"]
    X_test_scaled = data["X_test_scaled"]
    y_test = data["y_test"]

    normal_indices = np.where(y_test == 0)[0][:5]
    anomaly_indices = np.where(y_test == 1)[0][:5]
    sample_indices = np.concatenate([normal_indices, anomaly_indices])

    sample_raw = X_test_raw[sample_indices]
    sample_scaled = X_test_scaled[sample_indices]
    pre_save_preds = best_model.predict(sample_scaled, verbose=0)
    pre_save_errors = compute_common_reconstruction_error(sample_scaled, pre_save_preds)

    # Modeli ve scaler'ı kaydet
    best_model.save(MODEL_PATH)
    joblib.dump(data["scaler"], SCALER_PATH)

    # Anlık yükleme doğrulaması
    reloaded_model = tf.keras.models.load_model(MODEL_PATH)
    post_load_preds = reloaded_model.predict(sample_scaled, verbose=0)
    is_exact_match = bool(np.allclose(pre_save_preds, post_load_preds, rtol=1e-5, atol=1e-6))
    max_abs_diff = float(np.max(np.abs(pre_save_preds - post_load_preds)))
    assert is_exact_match, f"Kaydedilen model tahminleri eşleşmiyor! max_diff={max_abs_diff}"

    steps_per_epoch = math.ceil(len(data["X_train_scaled"]) / BATCH_SIZE)

    config_payload = {
        "project_name": "Endüstriyel Anomali Tespit Sistemi (Autoencoder)",
        "seed": SEED,
        "best_model_key": best_key,
        "best_model_name": best_art["spec"]["display_name"],
        "loss_function": best_art["spec"]["loss_name"],
        "selection_criterion": "Lowest Validation Common Reconstruction Error (MSE)",
        "validation_common_mse": best_val_mse,
        "threshold": best_threshold,
        "threshold_percentile": THRESHOLD_PERCENTILE,
        "reconstruction_error_metric": "MSE (mean squared error per sample across 6 scaled features)",
        "feature_columns": SENSOR_COLUMNS,
        "excluded_columns": EXCLUDED_COLUMNS_EXPLANATION,
        "normal_ranges": {k: list(v) for k, v in NORMAL_RANGES.items()},
        "scaler_type": "StandardScaler",
        "architecture": {
            "input_dim": len(SENSOR_COLUMNS),
            "encoder_layers": [64, 32, 16],
            "bottleneck_dim": 3,
            "decoder_layers": [16, 32, 64],
            "output_dim": len(SENSOR_COLUMNS),
            "hidden_activation": "relu",
            "output_activation": "linear",
            "total_parameters": total_params,
        },
        "hyperparameters": {
            "optimizer": "Adam",
            "learning_rate": LEARNING_RATE,
            "epochs": EPOCHS,
            "batch_size": BATCH_SIZE,
            "huber_delta": HUBER_DELTA,
            "train_samples": int(len(data["X_train_scaled"])),
            "val_samples": int(len(data["X_val_scaled"])),
            "test_samples": int(len(data["X_test_scaled"])),
            "steps_per_epoch": steps_per_epoch,
            "iterations_per_model": steps_per_epoch * EPOCHS,
            "total_iterations_three_models": steps_per_epoch * EPOCHS * 3,
        },
        "model_files": {
            "model_path": MODEL_PATH.name,
            "scaler_path": SCALER_PATH.name,
            "results_path": RESULTS_PATH.name,
            "dataset_path": DATASET_PATH.name,
        },
        "verification_samples": {
            "description": "Kaydetme öncesi (pre-save) referans girdi ve tahminler; predict.py içinde np.allclose ile doğrulanır.",
            "raw_inputs": sample_raw.tolist(),
            "true_labels": y_test[sample_indices].tolist(),
            "pre_save_predictions": pre_save_preds.tolist(),
            "pre_save_errors": pre_save_errors.tolist(),
        },
    }

    with open(CONFIG_PATH, "w", encoding="utf-8") as f:
        json.dump(config_payload, f, ensure_ascii=False, indent=2)

    print(f"Model kaydedildi  : {MODEL_PATH}")
    print(f"Scaler kaydedildi : {SCALER_PATH}")
    print(f"Config kaydedildi : {CONFIG_PATH}")
    print(
        f"Kaydetme/Yükleme Eşleşme Testi (np.allclose): "
        f"{'BAŞARILI' if is_exact_match else 'BAŞARISIZ'} (max_abs_diff={max_abs_diff:.2e})"
    )


def main() -> None:
    set_global_seeds(SEED)

    # 1. Veri seti üretimi
    df = generate_factory_dataset(DATASET_PATH, seed=SEED)

    # 2. Ön işleme
    data = preprocess_data(df, seed=SEED)

    # 3 & 4. Model kurulumu ve kayıp fonksiyonu deneyleri
    results_df, artifacts_by_model = run_loss_experiments(data)

    # 5. Grafikler
    generate_plots(results_df, artifacts_by_model, data["y_test"])

    # 6. En iyi modelin kaydedilmesi
    total_params = int(next(iter(artifacts_by_model.values()))["model"].count_params())
    select_and_save_best_model(results_df, artifacts_by_model, data, total_params)

    print("\n" + "=" * 78)
    print("TÜM EĞİTİM, DEĞERLENDİRME VE KAYIT ADIMLARI BAŞARIYLA TAMAMLANDI.")
    print("=" * 78)


if __name__ == "__main__":
    main()
