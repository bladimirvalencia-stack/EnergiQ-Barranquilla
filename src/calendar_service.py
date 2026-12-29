"""
Servicio de Calendario de Días Especiales — Colombia y Barranquilla.
"""

from __future__ import annotations

from typing import Dict, Tuple

import numpy as np
import pandas as pd

try:
    import holidays as _holidays_lib
except ImportError:
    _holidays_lib = None


FALLBACK_CO_HOLIDAYS = {
    (1, 1): "Año Nuevo",
    (5, 1): "Día del Trabajo",
    (7, 20): "Día de la Independencia",
    (8, 7): "Batalla de Boyacá",
    (12, 8): "Día de la Inmaculada Concepción",
    (12, 25): "Navidad",
}

DAY_NAMES_ES = {
    0: "Lunes",
    1: "Martes",
    2: "Miércoles",
    3: "Jueves",
    4: "Viernes",
    5: "Sábado",
    6: "Domingo",
}


def get_colombia_holiday_map(years: list[int]) -> Dict[object, str]:
    if _holidays_lib is not None:
        try:
            co = _holidays_lib.country_holidays("CO", years=years, language="es")
            return {d: str(name) for d, name in co.items()}
        except Exception:
            co = _holidays_lib.country_holidays("CO", years=years)
            return {d: str(name) for d, name in co.items()}

    result = {}
    for y in years:
        for (m, day), name in FALLBACK_CO_HOLIDAYS.items():
            result[pd.Timestamp(year=y, month=m, day=day).date()] = name
    return result


def annotate_special_days(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    ts_idx = pd.DatetimeIndex(out["timestamp"])
    years = sorted(ts_idx.year.unique().tolist())
    hol_map = get_colombia_holiday_map(years)

    dates = ts_idx.date
    dow = ts_idx.dayofweek

    out["date"] = dates
    out["day_of_week"] = dow
    out["dia_semana_nombre"] = pd.Series(dow, index=out.index).map(DAY_NAMES_ES)
    out["is_weekend"] = (dow >= 5).astype(int)
    out["nombre_festivo"] = [hol_map.get(d, "") for d in dates]
    out["is_holiday_co"] = (out["nombre_festivo"] != "").astype(int)
    out["is_non_working"] = ((out["is_weekend"] == 1) | (out["is_holiday_co"] == 1)).astype(int)

    out["tipo_dia"] = np.where(
        out["is_holiday_co"] == 1,
        "Festivo Colombia",
        np.where(out["is_weekend"] == 1, "Fin de Semana", "Día Laboral"),
    )
    out["es_dia_especial"] = (out["tipo_dia"] != "Día Laboral").astype(int)
    return out


def build_special_days_analytics(df_final: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    agg_dict = {
        "kwh_dia": ("kwh", "sum"),
        "exceso_kwh_dia": ("exceso_kwh", "sum"),
        "sobrecosto_cop_dia": ("sobrecosto_cop", "sum"),
        "anomalias_dia": ("is_anomaly", "sum"),
        "criticas_dia": ("severidad", lambda s: int((s == "Crítica").sum())),
        "temp_media_c": ("temperatura_c", "mean"),
        "humedad_media_pct": ("humedad_pct", "mean"),
        "sensacion_media_c": ("sensacion_termica_c", "mean"),
        "estado_predominante": ("estado_tiempo", lambda s: s.mode().iloc[0] if not s.empty else "Despejado"),
        "tipo_dia": ("tipo_dia", "first"),
        "nombre_festivo": ("nombre_festivo", "first"),
        "dia_semana": ("dia_semana_nombre", "first"),
        "year_month": ("year_month", "first"),
        "es_dia_especial": ("es_dia_especial", "first"),
    }

    daily_df = (
        df_final.groupby("date", as_index=False)
        .agg(**agg_dict)
        .sort_values("date")
        .reset_index(drop=True)
    )
    daily_df["kwh_dia"] = np.round(daily_df["kwh_dia"], 2)
    daily_df["exceso_kwh_dia"] = np.round(daily_df["exceso_kwh_dia"], 2)
    daily_df["sobrecosto_cop_dia"] = np.round(daily_df["sobrecosto_cop_dia"], 0)
    daily_df["temp_media_c"] = np.round(daily_df["temp_media_c"], 1)
    daily_df["humedad_media_pct"] = np.round(daily_df["humedad_media_pct"], 1)
    daily_df["sensacion_media_c"] = np.round(daily_df["sensacion_media_c"], 1)

    special_sample_df = daily_df[daily_df["es_dia_especial"] == 1].copy()

    hourly_profile_df = (
        df_final.groupby(["tipo_dia", "hour"], as_index=False)
        .agg(kwh_promedio=("kwh", "mean"), sensacion_promedio=("sensacion_termica_c", "mean"))
    )
    hourly_profile_df["kwh_promedio"] = np.round(hourly_profile_df["kwh_promedio"], 3)
    hourly_profile_df["sensacion_promedio"] = np.round(hourly_profile_df["sensacion_promedio"], 1)

    return daily_df, special_sample_df, hourly_profile_df
