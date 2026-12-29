"""
Pruebas integrales del pipeline de Auditoría Energética Residencial (Barranquilla).
"""

import io
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.anomaly_engine import evaluate_model, run_anomaly_detection
from src.calendar_service import build_special_days_analytics
from src.data_generator import get_or_create_calibrated_dataset
from src.etl_pipeline import run_etl_pipeline
from src.tariff_calculator import CONSUMO_SUBSISTENCIA_KWH, apply_tariff_and_diagnostics
from src.weather_service import get_barranquilla_forecast


def test_xml_and_csv_auto_transformation() -> None:
    xml_payload = (
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        '<edificio nombre="Torres del Caribe">\n'
        '  <mediciones>\n'
        '    <lectura><fecha>2025-07-20</fecha><hora>01:00:00</hora><consumo_wh>2500</consumo_wh></lectura>\n'
        '    <lectura><fecha>2025-07-20</fecha><hora>02:00:00</hora><consumo_wh>2100</consumo_wh></lectura>\n'
        '    <lectura><fecha>2025-07-20</fecha><hora>14:00:00</hora><consumo_wh>6800</consumo_wh></lectura>\n'
        '    <lectura><fecha>2025-07-21</fecha><hora>19:00:00</hora><consumo_wh>8900</consumo_wh></lectura>\n'
        '  </mediciones>\n'
        '</edificio>'
    ).encode("utf-8")

    df_xml, rep_xml = run_etl_pipeline(io.BytesIO(xml_payload), filename="medidor.xml", fetch_live_weather=False)
    assert rep_xml.source_format == "XML"
    assert len(df_xml) == 4
    assert abs(df_xml["kwh"].iloc[0] - 2.5) < 1e-6
    assert {"temperatura_c", "humedad_pct", "sensacion_termica_c", "estado_tiempo"}.issubset(df_xml.columns)
    assert df_xml["is_holiday_co"].iloc[0] == 1
    print(f"[OK] XML auto-transformado: 4 registros, Wh->kWh, festivo='{df_xml['nombre_festivo'].iloc[0]}'")

    csv_payload = "fecha_hora;energia\n2025-08-07 10:00:00;4,75\n2025-08-07 11:00:00;5,25\n".encode("utf-8")
    df_csv, rep_csv = run_etl_pipeline(io.BytesIO(csv_payload), filename="lecturas.csv", fetch_live_weather=False)
    assert rep_csv.source_format == "CSV"
    assert abs(df_csv["kwh"].iloc[0] - 4.75) < 1e-6
    assert df_csv["is_holiday_co"].iloc[0] == 1
    print(f"[OK] CSV latinoamericano auto-transformado: festivo='{df_csv['nombre_festivo'].iloc[0]}'")


def test_only_above_expected_alerts(df_raw, df_scored) -> None:
    anoms = df_scored[df_scored["is_anomaly"] == 1]
    assert (anoms["kwh"] > anoms["expected_kwh"]).all(), "Se detectaron alertas con kwh <= expected_kwh"
    assert (anoms["z_score"] > 0).all(), "Se detectaron alertas con z_score <= 0"

    df_drop = df_raw.copy()
    df_drop.loc[1000:1047, "kwh"] = df_drop.loc[1000:1047, "kwh"] * 0.2
    df_drop_etl, _ = run_etl_pipeline(df_drop, fetch_live_weather=False)
    df_drop_scored, _ = run_anomaly_detection(df_drop_etl, contamination=0.05)

    drop_slice_anoms = int(df_drop_scored.loc[1000:1047, "is_anomaly"].sum())
    assert drop_slice_anoms == 0, f"Se generaron {drop_slice_anoms} alertas en la caída de -80%"
    below_expected_anoms = int(
        ((df_drop_scored["is_anomaly"] == 1) & (df_drop_scored["kwh"] <= df_drop_scored["expected_kwh"])).sum()
    )
    assert below_expected_anoms == 0, f"Se generaron {below_expected_anoms} alertas por debajo del esperado"
    print("[OK] Solo alertas sobre el esperado: 0 falsas alertas en caída de -80% (48h).")


def run_all_checks() -> None:
    test_xml_and_csv_auto_transformation()

    df_raw, _ = get_or_create_calibrated_dataset(base_dir=ROOT, force_regenerate=True)
    assert len(df_raw) == 8760

    df_etl, report = run_etl_pipeline(df_raw, fetch_live_weather=False)
    assert report.clean_rows == 8760

    df_scored, meta = run_anomaly_detection(df_etl, contamination=0.05)
    assert meta.model_size_kb < 5120.0

    test_only_above_expected_alerts(df_raw, df_scored)

    metrics = evaluate_model(df_scored)
    assert metrics is not None
    print(f"Precision: {metrics.precision:.4f} | Recall: {metrics.recall:.4f} | F1: {metrics.f1_score:.4f} | ROC-AUC: {metrics.roc_auc:.4f}")
    assert metrics.f1_score >= 0.75

    df_final, df_monthly, fin = apply_tariff_and_diagnostics(df_scored, estrato=3, num_units=20, cu_cop_kwh=950.0)
    assert CONSUMO_SUBSISTENCIA_KWH == 173.0
    assert len(df_monthly) == 12

    daily_df, special_df, hourly_prof = build_special_days_analytics(df_final)
    n_holidays = int((daily_df["tipo_dia"] == "Festivo Colombia").sum())
    n_weekends = int((daily_df["tipo_dia"] == "Fin de Semana").sum())
    assert n_holidays >= 15 and n_weekends >= 90
    assert len(special_df) == n_holidays + n_weekends

    df_fc = get_barranquilla_forecast(days=7)
    assert len(df_fc) >= 168
    print(f"[OK] Calendario Colombia: {n_holidays} festivos + {n_weekends} días fin de semana.")
    print(f"[OK] Proyección climática Barranquilla: {len(df_fc)} horas ({df_fc['fuente_clima'].iloc[0]}).")
    print("ALL_TESTS_PASSED")


if __name__ == "__main__":
    run_all_checks()
