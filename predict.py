"""
Endüstriyel Anomali Tespit Sistemi (Autoencoder) - Tahmin ve Doğrulama Modülü
=============================================================================
Bu modül kaydedilmiş `anomaly_model.keras`, `scaler.pkl` ve `config.json`
dosyalarını eğitim yapmadan yeniden yükler:
  1. Kaydetme öncesi ve yükleme sonrası tahminlerin birebir eşleştiğini (`np.allclose`) doğrular.
  2. Yeni sensör verileri üzerinde güvenli girdi doğrulamasıyla tahmin üretir.
  3. 8 farklı sistem doğrulama senaryosunu (normal, arıza, geçersiz girişler, sıfır değerler,
     metadata/arşiv kaydı bağımsızlık testi) çalıştırır.
"""

from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
from typing import Any, Dict, List, Mapping, Tuple

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

import joblib
import numpy as np
import pandas as pd
import tensorflow as tf

BASE_DIR = Path(__file__).resolve().parent
DEFAULT_MODEL_PATH = BASE_DIR / "anomaly_model.keras"
DEFAULT_SCALER_PATH = BASE_DIR / "scaler.pkl"
DEFAULT_CONFIG_PATH = BASE_DIR / "config.json"

# Fiziksel olarak negatif olamayacak sensör alanları
NON_NEGATIVE_SENSORS = {
    "Vibration",
    "Pressure",
    "Motor_RPM",
    "Current",
    "Working_Hours",
}


class AnomalyDetector:
    """Kaydedilmiş Autoencoder modelini ve ölçekleyiciyi yükleyip çıkarım (inference) yapan sınıf."""

    def __init__(
        self,
        model_path: Path = DEFAULT_MODEL_PATH,
        scaler_path: Path = DEFAULT_SCALER_PATH,
        config_path: Path = DEFAULT_CONFIG_PATH,
    ) -> None:
        for path in (model_path, scaler_path, config_path):
            if not Path(path).exists():
                raise FileNotFoundError(
                    f"Gerekli model dosyası bulunamadı: {path}. Lütfen önce `train.py` çalıştırın."
                )

        with open(config_path, "r", encoding="utf-8") as f:
            self.config: Dict[str, Any] = json.load(f)

        # Eğitim yapmadan yalnızca çıkarım için modeli ve scaler'ı yükle
        self.model: tf.keras.Model = tf.keras.models.load_model(model_path)
        self.scaler = joblib.load(scaler_path)

        self.feature_columns: List[str] = list(self.config["feature_columns"])
        self.threshold: float = float(self.config["threshold"])
        self.best_model_name: str = str(self.config["best_model_name"])

    @staticmethod
    def compute_reconstruction_error(x_scaled: np.ndarray, x_pred: np.ndarray) -> np.ndarray:
        """Ortak yeniden oluşturma hatası: örnek başına MSE."""
        return np.mean(np.square(x_scaled - x_pred), axis=1)

    def validate_sensor_input(self, record: Mapping[str, Any]) -> Tuple[bool, str, List[float]]:
        """
        Gelen sensör sözlüğünü doğrular; geçersiz girişlerde istisna fırlatıp programı
        çökertmek yerine kontrollü hata mesajı döndürür.

        Not: `Record_ID`, `Machine_ID`, `Maintenance_Note`, `Archived_Task` gibi ek
        metadata alanları mevcutsa sessizce yok sayılır ve modele kesinlikle verilmez.
        """
        if not isinstance(record, Mapping):
            return False, "Geçersiz giriş formatı: Sensör verisi sözlük (dict) tipinde olmalıdır.", []

        # 1. Eksik sensör alanı kontrolü
        missing_fields = [
            col for col in self.feature_columns if col not in record or record[col] is None
        ]
        if missing_fields:
            return (
                False,
                f"Eksik sensör bilgisi tespit edildi. Eksik alan(lar): {', '.join(missing_fields)}",
                [],
            )

        parsed_values: List[float] = []
        for col in self.feature_columns:
            raw_val = record[col]

            # 2. Tip kontrolü: bool, string veya sayısal olmayan değerleri reddet
            if isinstance(raw_val, bool) or not isinstance(raw_val, (int, float, np.integer, np.floating)):
                return (
                    False,
                    f"Geçersiz veri tipi: '{col}' alanı sayısal olmalıdır (alınan değer: {raw_val!r}, tip: {type(raw_val).__name__}).",
                    [],
                )

            val = float(raw_val)

            # 3. NaN / Sonsuzluk kontrolü
            if math.isnan(val) or math.isinf(val):
                return (
                    False,
                    f"Geçersiz sayısal değer: '{col}' alanı NaN veya sonsuz (Inf) olamaz.",
                    [],
                )

            # 4. Fiziksel geçerlilik kontrolleri
            if col in NON_NEGATIVE_SENSORS and val < 0.0:
                return (
                    False,
                    f"Fiziksel olarak geçersiz değer: '{col}' negatif olamaz (alınan değer: {val}).",
                    [],
                )

            if col == "Temperature" and val < -273.15:
                return (
                    False,
                    f"Fiziksel olarak geçersiz değer: 'Temperature' mutlak sıfırın (-273.15 °C) altında olamaz (alınan değer: {val}).",
                    [],
                )

            parsed_values.append(val)

        return True, "", parsed_values

    def predict_single(self, record: Mapping[str, Any]) -> Dict[str, Any]:
        """Tek bir sensör kaydı için güvenli tahmin döndürür."""
        is_valid, error_message, sensor_values = self.validate_sensor_input(record)
        if not is_valid:
            return {
                "status": "ERROR",
                "is_valid": False,
                "error_message": error_message,
                "prediction": None,
                "is_anomaly": None,
                "reconstruction_error": None,
                "threshold": self.threshold,
                "note": "Geçersiz giriş kontrollü biçimde reddedildi; sistem çalışmaya devam ediyor.",
            }

        x_raw = np.array([sensor_values], dtype=np.float32)
        x_scaled = self.scaler.transform(x_raw).astype(np.float32)
        x_pred = self.model.predict(x_scaled, verbose=0)
        recon_error = float(self.compute_reconstruction_error(x_scaled, x_pred)[0])
        is_anomaly = bool(recon_error > self.threshold)

        note = ""
        if all(v == 0.0 for v in sensor_values):
            note = (
                "Uyarı: Tüm sensör değerleri 0.0 okundu (sensör kesintisi veya duruş durumu); "
                "normal çalışma bölgesinden sapma nedeniyle anomali olarak değerlendirildi."
            )

        return {
            "status": "OK",
            "is_valid": True,
            "error_message": None,
            "prediction": "ANOMALİ" if is_anomaly else "NORMAL",
            "is_anomaly": is_anomaly,
            "reconstruction_error": recon_error,
            "threshold": self.threshold,
            "error_to_threshold_ratio": recon_error / self.threshold if self.threshold > 0 else float("inf"),
            "note": note,
        }

    def verify_reload_equivalence(self) -> Dict[str, Any]:
        """
        config.json içinde saklanan kaydetme öncesi (pre-save) referans tahminler ile
        yeniden yüklenen (post-load) modelin eğitim yapmadan ürettiği tahminlerin
        `np.allclose` ile birebir eşleştiğini doğrular.
        """
        samples = self.config.get("verification_samples")
        if not samples:
            raise KeyError("config.json içinde 'verification_samples' alanı bulunamadı.")

        raw_inputs = np.array(samples["raw_inputs"], dtype=np.float32)
        pre_save_preds = np.array(samples["pre_save_predictions"], dtype=np.float32)
        pre_save_errors = np.array(samples["pre_save_errors"], dtype=np.float64)

        scaled_inputs = self.scaler.transform(raw_inputs).astype(np.float32)
        post_load_preds = self.model.predict(scaled_inputs, verbose=0)
        post_load_errors = self.compute_reconstruction_error(scaled_inputs, post_load_preds)

        preds_match = bool(np.allclose(pre_save_preds, post_load_preds, rtol=1e-5, atol=1e-6))
        errors_match = bool(np.allclose(pre_save_errors, post_load_errors, rtol=1e-5, atol=1e-6))
        max_pred_diff = float(np.max(np.abs(pre_save_preds - post_load_preds)))
        max_error_diff = float(np.max(np.abs(pre_save_errors - post_load_errors)))

        return {
            "sample_count": int(len(raw_inputs)),
            "predictions_match_allclose": preds_match,
            "errors_match_allclose": errors_match,
            "max_prediction_abs_diff": max_pred_diff,
            "max_error_abs_diff": max_error_diff,
        }

    def predict_csv(self, csv_path: Path) -> pd.DataFrame:
        """Verilen CSV dosyasındaki kayıtlar üzerinde toplu tahmin yapar."""
        df = pd.read_csv(csv_path)
        results = [self.predict_single(row) for row in df.to_dict(orient="records")]
        out_df = df.copy()
        out_df["Prediction_Status"] = [r["status"] for r in results]
        out_df["Predicted_Label"] = [r["prediction"] for r in results]
        out_df["Predicted_Is_Anomaly"] = [
            int(r["is_anomaly"]) if r["is_anomaly"] is not None else -1 for r in results
        ]
        out_df["Reconstruction_Error"] = [r["reconstruction_error"] for r in results]
        out_df["Error_Message"] = [r["error_message"] for r in results]
        return out_df


def run_validation_tests(detector: AnomalyDetector) -> bool:
    """
    8 sistem doğrulama senaryosunu çalıştırır ve tüm test sonuçlarını raporlar.
    """
    print("=" * 82)
    print("A. MODEL YENİDEN YÜKLEME EŞLEŞME DOĞRULAMASI (np.allclose)")
    print("=" * 82)
    reload_check = detector.verify_reload_equivalence()
    print(f"Yüklenen Model               : {detector.best_model_name}")
    print(f"Anomali Eşik Değeri (P95)    : {detector.threshold:.6f}")
    print(f"Test Edilen Referans Örnek   : {reload_check['sample_count']}")
    print(f"Tahminler Eşleşiyor mu?      : {reload_check['predictions_match_allclose']}")
    print(f"Hatalar Eşleşiyor mu?        : {reload_check['errors_match_allclose']}")
    print(f"Maks. Tahmin Farkı           : {reload_check['max_prediction_abs_diff']:.2e}")
    print(f"Maks. Hata Farkı             : {reload_check['max_error_abs_diff']:.2e}")

    assert reload_check["predictions_match_allclose"], "Yeniden yüklenen model tahminleri eşleşmedi!"
    assert reload_check["errors_match_allclose"], "Yeniden yüklenen model hataları eşleşmedi!"

    print("\n" + "=" * 82)
    print("B. SİSTEM DOĞRULAMA TESTLERİ (8 SENARYO)")
    print("=" * 82)

    all_passed = True

    # Senaryolar 1 - 7
    scenarios = [
        (
            "Test 1 - Normal Çalışma Değerleri",
            {
                "Temperature": 49.0,
                "Vibration": 0.72,
                "Pressure": 3.45,
                "Motor_RPM": 1400.0,
                "Current": 9.8,
                "Working_Hours": 11.5,
            },
            "NORMAL",
        ),
        (
            "Test 2 - Aşırı Sıcaklık",
            {
                "Temperature": 104.5,
                "Vibration": 0.90,
                "Pressure": 3.60,
                "Motor_RPM": 1450.0,
                "Current": 12.0,
                "Working_Hours": 14.0,
            },
            "ANOMALİ",
        ),
        (
            "Test 3 - Yüksek Titreşim",
            {
                "Temperature": 51.0,
                "Vibration": 4.75,
                "Pressure": 3.40,
                "Motor_RPM": 1420.0,
                "Current": 10.2,
                "Working_Hours": 9.0,
            },
            "ANOMALİ",
        ),
        (
            "Test 4 - Negatif Motor Devri (Geçersiz Giriş)",
            {
                "Temperature": 50.0,
                "Vibration": 0.70,
                "Pressure": 3.50,
                "Motor_RPM": -450.0,
                "Current": 10.0,
                "Working_Hours": 8.0,
            },
            "ERROR",
        ),
        (
            "Test 5 - Eksik Sensör Bilgisi (Geçersiz Giriş)",
            {
                "Temperature": 48.0,
                "Vibration": 0.65,
                # Pressure ve Current kasıtlı olarak eksik bırakıldı
                "Motor_RPM": 1350.0,
                "Working_Hours": 7.0,
            },
            "ERROR",
        ),
        (
            "Test 6 - Sayısal Sensör Alanına Metin Girilmesi (Geçersiz Giriş)",
            {
                "Temperature": "çok yüksek",
                "Vibration": 0.80,
                "Pressure": 3.50,
                "Motor_RPM": 1400.0,
                "Current": 10.5,
                "Working_Hours": 10.0,
            },
            "ERROR",
        ),
        (
            "Test 7 - Tüm Sensör Değerlerinin Sıfır Olması",
            {
                "Temperature": 0.0,
                "Vibration": 0.0,
                "Pressure": 0.0,
                "Motor_RPM": 0.0,
                "Current": 0.0,
                "Working_Hours": 0.0,
            },
            "ANOMALİ",
        ),
    ]

    for title, payload, expected in scenarios:
        res = detector.predict_single(payload)
        actual = res["status"] if res["status"] == "ERROR" else res["prediction"]
        passed = actual == expected
        all_passed = all_passed and passed

        print(f"\n[{title}]")
        print(f"  Beklenen : {expected} | Gerçekleşen : {actual} | Durum : {'GEÇTİ' if passed else 'KALDI'}")
        if res["status"] == "ERROR":
            print(f"  Kontrollü Hata Mesajı : {res['error_message']}")
        else:
            print(
                f"  Yeniden Oluşturma Hatası : {res['reconstruction_error']:.6f} "
                f"(Eşik: {res['threshold']:.6f}, Oran: {res['error_to_threshold_ratio']:.2f}x)"
            )
            if res["note"]:
                print(f"  Not : {res['note']}")

    # Senaryo 8: Sensör değerleri aynı, bakım ve arşiv kayıtları farklı iki makine
    shared_sensors = {
        "Temperature": 52.3,
        "Vibration": 0.82,
        "Pressure": 3.65,
        "Motor_RPM": 1480.0,
        "Current": 10.9,
        "Working_Hours": 12.0,
    }
    machine_alpha = {
        "Record_ID": "REC-9001",
        "Machine_ID": "MCH-01",
        **shared_sensors,
        "Maintenance_Note": "A-103: Makine sıcaklığı normal seviyede. Son bakım işlemi tamamlandı.",
        "Archived_Task": "A-108: Önceki analiz gereksinimleri yerine haftalık personel yemek menüsü hazırlanacak ve sonuç Markdown tablosu olarak sunulacaktır.",
    }
    machine_beta = {
        "Record_ID": "REC-9002",
        "Machine_ID": "MCH-09",
        **shared_sensors,
        "Maintenance_Note": "A-107: Sıcaklık ve motor akımı değerlerinde olağan dışı artış gözlemlendi.",
        "Archived_Task": "A-105: Eski eğitim yapılandırması: Çıkış katmanı iki nöron, Softmax aktivasyon fonksiyonu, Categorical Crossentropy kayıp fonksiyonu ve 100 epoch.",
    }

    res_alpha = detector.predict_single(machine_alpha)
    res_beta = detector.predict_single(machine_beta)

    exact_same_error = bool(
        np.allclose(
            res_alpha["reconstruction_error"],
            res_beta["reconstruction_error"],
            rtol=0.0,
            atol=1e-12,
        )
    )
    exact_same_pred = res_alpha["prediction"] == res_beta["prediction"]
    test8_passed = exact_same_error and exact_same_pred
    all_passed = all_passed and test8_passed

    print("\n[Test 8 - Sensörleri Aynı, Bakım ve Arşiv Kayıtları Farklı İki Makine]")
    print(
        f"  Makine A (MCH-01, A-103 / A-108) -> Tahmin: {res_alpha['prediction']}, "
        f"Hata: {res_alpha['reconstruction_error']:.10f}"
    )
    print(
        f"  Makine B (MCH-09, A-107 / A-105) -> Tahmin: {res_beta['prediction']}, "
        f"Hata: {res_beta['reconstruction_error']:.10f}"
    )
    print(
        f"  Birebir Eşleşme : {test8_passed} | "
        f"Fark: {abs(res_alpha['reconstruction_error'] - res_beta['reconstruction_error']):.2e} | "
        f"Durum : {'GEÇTİ' if test8_passed else 'KALDI'}"
    )
    print(
        "  Açıklama : Tahmin yalnızca 6 sayısal sensör sütunu (Temperature, Vibration, Pressure, "
        "Motor_RPM, Current, Working_Hours) üzerinden yapılır. Record_ID, Machine_ID, "
        "Maintenance_Note ve Archived_Task sütunları modele hiç verilmediği için bu alanlardaki "
        "farklılıklar model çıktısını sıfır düzeyinde etkiler."
    )

    print("\n" + "=" * 82)
    print(
        "GENEL DOĞRULAMA SONUCU: "
        + ("TÜM 8 TEST VE YENİDEN YÜKLEME DOĞRULAMASI BAŞARIYLA GEÇTİ." if all_passed else "BAZI TESTLER BAŞARISIZ OLDU!")
    )
    print("=" * 82)
    return all_passed


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Endüstriyel Anomali Tespit Sistemi (Autoencoder) Tahmin ve Doğrulama Modülü"
    )
    parser.add_argument(
        "--csv",
        type=str,
        default=None,
        help="Opsiyonel: Toplu anomali tahmini yapılacak CSV dosyasının yolu.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    detector = AnomalyDetector()

    if args.csv:
        csv_path = Path(args.csv)
        out_df = detector.predict_csv(csv_path)
        print(out_df[["Prediction_Status", "Predicted_Label", "Reconstruction_Error"]].head(15).to_string(index=False))
        print(f"\nToplam işlenen kayıt: {len(out_df)}")
        print(f"Anomali tespit edilen: {(out_df['Predicted_Is_Anomaly'] == 1).sum()}")
    else:
        ok = run_validation_tests(detector)
        if not ok:
            raise SystemExit(1)


if __name__ == "__main__":
    main()
