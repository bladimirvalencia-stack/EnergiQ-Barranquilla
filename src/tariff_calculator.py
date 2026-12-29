"""
Motor Tarifario Regulatorio (CREG / UPME) y Diagnóstico Prescriptivo — Barranquilla, Atlántico.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Tuple

import numpy as np
import pandas as pd


CONSUMO_SUBSISTENCIA_KWH = 173.0
DEFAULT_CU_COP = 915.0

STRATUM_CONFIG: Dict[int, Dict[str, float | str]] = {
    3: {
        "label": "Estrato 3 (Subsidio 15% hasta 173 kWh/mes)",
        "subsidy_rate": 0.15,
        "contribution_rate": 0.0,
    },
    4: {
        "label": "Estrato 4 (Tarifa plena CU — 0% subsidio / 0% contribución)",
        "subsidy_rate": 0.0,
        "contribution_rate": 0.0,
    },
}


@dataclass
class FinancialSummary:
    total_kwh: float
    avg_monthly_kwh_per_unit: float
    pct_subsistence_threshold: float
    total_anomalies: int
    count_leve: int
    count_moderada: int
    count_critica: int
    excess_kwh_total: float
    sobrecosto_anomalias_cop: float
    perdida_subsidio_cop: float
    impacto_financiero_total_cop: float
    months_over_subsistence: int
    total_months: int


def _diagnose_row(row: pd.Series) -> Tuple[str, str]:
    sev = row["severidad"]
    if sev == "Normal":
        return "Operación normal", "Sin acción requerida."

    hour = int(row["hour"])
    z = float(row["z_score"])
    ratio = float(row["ratio_vs_baseline"])
    temp = float(row["temperatura_c"])
    is_overnight = int(row["is_overnight"]) == 1
    is_peak = int(row["is_peak_hour"]) == 1

    if sev == "Crítica":
        if is_overnight and ratio > 2.5:
            return (
                f"Consumo basal nocturno > 250% ({ratio*100:.0f}%) entre 01:00 y 05:00",
                "Revisar termostato de chiller, bomba hidroneumática, fuga a tierra o derivación no autorizada.",
            )
        return (
            f"Pico extremo de demanda (Z=+{z:.2f}, {ratio*100:.0f}% del basal) a las {hour:02d}:00",
            "Inspeccionar compresores de A/C, tableros de zonas comunes y posibles sobrecargas o fallas de aislamiento.",
        )

    if sev == "Moderada":
        if is_peak:
            return (
                f"Sobrecarga térmica en hora punta ({hour:02d}:00, {temp:.1f} °C, > P90 histórico)",
                "Escalonar encendido de climatización/zonas comunes para evitar pérdida de subsidio sobre 173 kWh/mes.",
            )
        return (
            f"Desviación operativa moderada (Z={z:+.2f}) con temperatura ambiente de {temp:.1f} °C",
            "Auditar programación de bombas, ascensores y equipos de climatización en horarios de alta demanda.",
        )

    return (
        f"Desviación puntual menor en consumo diurno (Z={z:+.2f})",
        "Monitorear encendido imprevisto de cargas auxiliares (motobombas, iluminación común o mantenimientos).",
    )


def apply_tariff_and_diagnostics(
    df_scored: pd.DataFrame,
    estrato: int = 3,
    num_units: int = 20,
    cu_cop_kwh: float = DEFAULT_CU_COP,
) -> Tuple[pd.DataFrame, pd.DataFrame, FinancialSummary]:
    cfg = STRATUM_CONFIG.get(estrato, STRATUM_CONFIG[3])
    subsidy_rate = float(cfg["subsidy_rate"])
    cu_subsidized = cu_cop_kwh * (1.0 - subsidy_rate)
    building_subsistence_limit = CONSUMO_SUBSISTENCIA_KWH * max(1, num_units)

    df = df_scored.copy()

    df["exceso_kwh"] = np.where(
        df["is_anomaly"] == 1,
        np.maximum(0.0, df["kwh"] - df["expected_kwh"]),
        0.0,
    )
    df["exceso_kwh"] = np.round(df["exceso_kwh"], 3)

    monthly = (
        df.groupby("year_month", as_index=False)
        .agg(
            consumo_total_kwh=("kwh", "sum"),
            consumo_esperado_kwh=("expected_kwh", "sum"),
            exceso_anomalias_kwh=("exceso_kwh", "sum"),
            horas_registradas=("kwh", "count"),
            anomalias_total=("is_anomaly", "sum"),
            temp_media_c=("temperatura_c", "mean"),
        )
        .sort_values("year_month")
        .reset_index(drop=True)
    )

    days_in_slice = np.maximum(1.0, monthly["horas_registradas"] / 24.0)
    prorated_limit = building_subsistence_limit * np.minimum(1.0, days_in_slice / 30.0)

    monthly["kwh_por_unidad"] = np.round(monthly["consumo_total_kwh"] / max(1, num_units), 2)
    monthly["tope_subsistencia_edificio_kwh"] = np.round(prorated_limit, 1)
    monthly["pct_umbral_subsistencia"] = np.round(
        (monthly["consumo_total_kwh"] / np.maximum(prorated_limit, 1.0)) * 100.0, 1
    )
    monthly["supera_subsistencia"] = monthly["consumo_total_kwh"] > prorated_limit

    def _bill_cop(total_kwh_series: pd.Series, limit_series: pd.Series) -> pd.Series:
        sub_kwh = np.minimum(total_kwh_series, limit_series)
        exc_kwh = np.maximum(0.0, total_kwh_series - limit_series)
        return sub_kwh * cu_subsidized + exc_kwh * cu_cop_kwh

    monthly["factura_real_cop"] = np.round(_bill_cop(monthly["consumo_total_kwh"], prorated_limit), 0)
    monthly["factura_sin_anomalias_cop"] = np.round(
        _bill_cop(np.maximum(0.0, monthly["consumo_total_kwh"] - monthly["exceso_anomalias_kwh"]), prorated_limit),
        0,
    )
    monthly["sobrecosto_total_mes_cop"] = np.round(
        np.maximum(0.0, monthly["factura_real_cop"] - monthly["factura_sin_anomalias_cop"]), 0
    )
    monthly["kwh_sobre_tope"] = np.round(np.maximum(0.0, monthly["consumo_total_kwh"] - prorated_limit), 2)
    monthly["perdida_subsidio_mes_cop"] = np.round(monthly["kwh_sobre_tope"] * cu_cop_kwh * subsidy_rate, 0)

    over_map = dict(zip(monthly["year_month"], monthly["supera_subsistencia"]))
    df["mes_supera_subsistencia"] = df["year_month"].map(over_map).fillna(False)

    effective_rate = np.where(df["mes_supera_subsistencia"], cu_cop_kwh, cu_subsidized)
    df["tarifa_aplicada_cop_kwh"] = np.round(effective_rate, 1)
    df["sobrecosto_cop"] = np.round(df["exceso_kwh"] * effective_rate, 0)

    causas = np.full(len(df), "Operación normal", dtype=object)
    acciones = np.full(len(df), "Sin acción requerida.", dtype=object)

    anom_indices = df.index[df["is_anomaly"] == 1]
    for idx in anom_indices:
        causa, accion = _diagnose_row(df.loc[idx])
        causas[idx] = causa
        acciones[idx] = accion

    df["causa_probable"] = causas
    df["accion_recomendada"] = acciones

    total_kwh = float(df["kwh"].sum())
    total_months = max(1, len(monthly))
    avg_monthly_kwh_per_unit = float(monthly["kwh_por_unidad"].mean())
    pct_subsistence = (avg_monthly_kwh_per_unit / CONSUMO_SUBSISTENCIA_KWH) * 100.0

    sev_counts = df["severidad"].value_counts()
    count_leve = int(sev_counts.get("Leve", 0))
    count_moderada = int(sev_counts.get("Moderada", 0))
    count_critica = int(sev_counts.get("Crítica", 0))

    summary = FinancialSummary(
        total_kwh=round(total_kwh, 1),
        avg_monthly_kwh_per_unit=round(avg_monthly_kwh_per_unit, 1),
        pct_subsistence_threshold=round(pct_subsistence, 1),
        total_anomalies=count_leve + count_moderada + count_critica,
        count_leve=count_leve,
        count_moderada=count_moderada,
        count_critica=count_critica,
        excess_kwh_total=round(float(df["exceso_kwh"].sum()), 1),
        sobrecosto_anomalias_cop=round(float(df["sobrecosto_cop"].sum()), 0),
        perdida_subsidio_cop=round(float(monthly["perdida_subsidio_mes_cop"].sum()), 0),
        impacto_financiero_total_cop=round(float(monthly["sobrecosto_total_mes_cop"].sum()), 0),
        months_over_subsistence=int(monthly["supera_subsistencia"].sum()),
        total_months=total_months,
    )

    return df, monthly, summary
