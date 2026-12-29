"""
Servicio Automático de Clima e Histórico/Proyección IDEAM — Barranquilla, Atlántico.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, timedelta
from typing import Tuple

import numpy as np
import pandas as pd
import requests


BAQ_LAT = 10.8896
BAQ_LON = -74.7808
BAQ_TZ = "America/Bogota"

WMO_WEATHER_ES = {
    0: "Despejado",
    1: "Mayormente despejado",
    2: "Parcialmente nublado",
    3: "Nublado",
    45: "Neblina",
    48: "Neblina densa",
    51: "Llovizna ligera",
    53: "Llovizna moderada",
    55: "Llovizna intensa",
    61: "Lluvia ligera",
    63: "Lluvia moderada",
    65: "Lluvia fuerte",
    80: "Chubascos ligeros",
    81: "Chubascos moderados",
    82: "Chubascos fuertes",
    95: "Tormenta eléctrica",
    96: "Tormenta con granizo leve",
    99: "Tormenta fuerte",
}


@dataclass
class WeatherEnrichmentInfo:
    source_summary: str
    live_rows: int
    calibrated_rows: int
    avg_temp_c: float
    avg_humidity_pct: float
    avg_heat_index_c: float


def compute_heat_index_c(temp_c: np.ndarray, rh_pct: np.ndarray) -> np.ndarray:
    t_f = temp_c * 9.0 / 5.0 + 32.0
    rh = np.clip(rh_pct, 10.0, 100.0)
    hi_simple = 0.5 * (t_f + 61.0 + (t_f - 68.0) * 1.2 + rh * 0.094)
    hi_full = (
        -42.379
        + 2.04901523 * t_f
        + 10.14333127 * rh
        - 0.22475541 * t_f * rh
        - 0.00683783 * (t_f ** 2)
        - 0.05481717 * (rh ** 2)
        + 0.00122874 * (t_f ** 2) * rh
        + 0.00085282 * t_f * (rh ** 2)
        - 0.00000199 * (t_f ** 2) * (rh ** 2)
    )
    hi_f = np.where((t_f >= 80.0) & (rh >= 40.0), hi_full, hi_simple)
    hi_c = (hi_f - 32.0) * 5.0 / 9.0
    return np.round(np.maximum(temp_c, hi_c), 2)


def _calibrated_ideam_weather(timestamps: pd.DatetimeIndex) -> pd.DataFrame:
    doy = timestamps.dayofyear.to_numpy()
    hour = timestamps.hour.to_numpy()
    month = timestamps.month.to_numpy()

    seasonal_t = 28.2 - 1.3 * np.cos(2 * np.pi * (doy - 45) / 365.0)
    diurnal_t = 3.8 * np.sin(2 * np.pi * (hour - 8) / 24.0)
    temp_c = np.round(np.clip(seasonal_t + diurnal_t, 23.0, 36.8), 2)

    seasonal_rh = 79.0 + 4.5 * np.sin(2 * np.pi * (doy - 120) / 365.0)
    diurnal_rh = -9.5 * np.sin(2 * np.pi * (hour - 8) / 24.0)
    rh_pct = np.round(np.clip(seasonal_rh + diurnal_rh, 55.0, 95.0), 1)

    heat_index_c = compute_heat_index_c(temp_c, rh_pct)

    is_rainy_season = (month >= 5) & (month <= 11)
    estados = np.where(
        is_rainy_season & (rh_pct >= 86.0) & (hour >= 14) & (hour <= 20),
        "Lluvia moderada",
        np.where(
            is_rainy_season & (rh_pct >= 82.0),
            "Parcialmente nublado",
            np.where(
                (~is_rainy_season) & (hour >= 10) & (hour <= 16),
                "Despejado (Alisios)",
                "Mayormente despejado",
            ),
        ),
    )

    return pd.DataFrame(
        {
            "timestamp_hour": timestamps.floor("h"),
            "temperatura_c": temp_c,
            "humedad_pct": rh_pct,
            "sensacion_termica_c": heat_index_c,
            "estado_tiempo": estados,
            "fuente_clima": "IDEAM Calibrado (Barranquilla)",
        }
    )


def _fetch_open_meteo_range(start_d: date, end_d: date, is_archive: bool) -> pd.DataFrame | None:
    url = (
        "https://archive-api.open-meteo.com/v1/archive"
        if is_archive
        else "https://api.open-meteo.com/v1/forecast"
    )
    params = {
        "latitude": BAQ_LAT,
        "longitude": BAQ_LON,
        "start_date": start_d.isoformat(),
        "end_date": end_d.isoformat(),
        "hourly": "temperature_2m,relative_humidity_2m,apparent_temperature,weather_code",
        "timezone": BAQ_TZ,
    }
    try:
        resp = requests.get(url, params=params, timeout=6)
        resp.raise_for_status()
        payload = resp.json()
        hourly = payload.get("hourly", {})
        times = hourly.get("time")
        if not times:
            return None

        codes = hourly.get("weather_code", [0] * len(times))
        estados = [WMO_WEATHER_ES.get(int(c) if c is not None else 0, "Parcialmente nublado") for c in codes]

        df_api = pd.DataFrame(
            {
                "timestamp_hour": pd.to_datetime(times).floor("h"),
                "temperatura_c": pd.to_numeric(hourly.get("temperature_2m"), errors="coerce"),
                "humedad_pct": pd.to_numeric(hourly.get("relative_humidity_2m"), errors="coerce"),
                "sensacion_termica_c": pd.to_numeric(hourly.get("apparent_temperature"), errors="coerce"),
                "estado_tiempo": estados,
                "fuente_clima": "Histórico Real (Barranquilla)" if is_archive else "Proyección Live (Barranquilla)",
            }
        )
        return df_api.dropna(subset=["timestamp_hour", "temperatura_c"])
    except Exception:
        return None


def enrich_with_automatic_weather(
    df: pd.DataFrame,
    fetch_live: bool = True,
) -> Tuple[pd.DataFrame, WeatherEnrichmentInfo]:
    out = df.copy()
    ts_hours = pd.DatetimeIndex(out["timestamp"]).floor("h")
    out["timestamp_hour"] = ts_hours

    min_d = ts_hours.min().date()
    max_d = ts_hours.max().date()
    today = date.today()

    live_frames = []
    if fetch_live:
        hist_end = min(max_d, today - timedelta(days=2))
        if min_d <= hist_end and (hist_end - min_d).days <= 370:
            df_hist = _fetch_open_meteo_range(min_d, hist_end, is_archive=True)
            if df_hist is not None and not df_hist.empty:
                live_frames.append(df_hist)

        fc_start = max(min_d, today - timedelta(days=2))
        fc_end = min(max_d, today + timedelta(days=14))
        if fc_start <= fc_end:
            df_fc = _fetch_open_meteo_range(fc_start, fc_end, is_archive=False)
            if df_fc is not None and not df_fc.empty:
                live_frames.append(df_fc)

    df_cal = _calibrated_ideam_weather(pd.DatetimeIndex(ts_hours.unique()).sort_values())

    if live_frames:
        df_live = (
            pd.concat(live_frames, ignore_index=True)
            .drop_duplicates(subset=["timestamp_hour"], keep="last")
        )
        weather_ref = df_cal.set_index("timestamp_hour")
        live_idx = df_live.set_index("timestamp_hour")
        weather_ref.update(live_idx)
        weather_ref = weather_ref.reset_index()
    else:
        weather_ref = df_cal

    had_temp = "temperatura_c" in out.columns and not out["temperatura_c"].isna().all()
    if had_temp:
        out = out.rename(columns={"temperatura_c": "_orig_temp_c"})
    elif "temperatura_c" in out.columns:
        out = out.drop(columns=["temperatura_c"])

    out = out.merge(weather_ref, on="timestamp_hour", how="left")

    if had_temp:
        out["temperatura_c"] = out["_orig_temp_c"].fillna(out["temperatura_c"])
        out = out.drop(columns=["_orig_temp_c"])
        out["sensacion_termica_c"] = compute_heat_index_c(
            out["temperatura_c"].to_numpy(),
            out["humedad_pct"].to_numpy(),
        )

    out["temperatura_c"] = np.round(out["temperatura_c"].astype(float), 2)
    out["humedad_pct"] = np.round(out["humedad_pct"].astype(float), 1)
    out["sensacion_termica_c"] = np.round(out["sensacion_termica_c"].astype(float), 2)
    out["cooling_degree_hour"] = np.round(np.maximum(0.0, out["sensacion_termica_c"] - 26.0), 2)
    out = out.drop(columns=["timestamp_hour"])

    live_rows = int(out["fuente_clima"].str.contains("Real|Live", na=False).sum())
    cal_rows = int(len(out) - live_rows)

    if live_rows > 0 and cal_rows == 0:
        src_summary = "Automático en vivo (Estación Barranquilla / Open-Meteo)"
    elif live_rows > 0 and cal_rows > 0:
        src_summary = f"Híbrido automático ({live_rows:,} h en vivo + {cal_rows:,} h calibrado IDEAM)".replace(",", ".")
    else:
        src_summary = "Automático calibrado IDEAM Barranquilla (offline/histórico)"

    info = WeatherEnrichmentInfo(
        source_summary=src_summary,
        live_rows=live_rows,
        calibrated_rows=cal_rows,
        avg_temp_c=round(float(out["temperatura_c"].mean()), 1),
        avg_humidity_pct=round(float(out["humedad_pct"].mean()), 1),
        avg_heat_index_c=round(float(out["sensacion_termica_c"].mean()), 1),
    )
    return out, info


def get_barranquilla_forecast(days: int = 7) -> pd.DataFrame:
    start_d = date.today()
    end_d = start_d + timedelta(days=max(1, days - 1))
    df_fc = _fetch_open_meteo_range(start_d, end_d, is_archive=False)

    if df_fc is None or df_fc.empty:
        ts_fc = pd.date_range(start=pd.Timestamp(start_d), periods=days * 24, freq="h")
        df_fc = _calibrated_ideam_weather(ts_fc)
        df_fc["fuente_clima"] = "Proyección Calibrada IDEAM (Barranquilla)"

    df_fc = df_fc.rename(columns={"timestamp_hour": "timestamp"}).copy()
    hi = df_fc["sensacion_termica_c"].to_numpy()
    df_fc["riesgo_termico"] = np.where(
        hi >= 38.0,
        "Alto (Pico A/C esperado)",
        np.where(hi >= 33.0, "Moderado", "Bajo"),
    )
    return df_fc
