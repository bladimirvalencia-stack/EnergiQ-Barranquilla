"""
Motor ETL y Transformación Automatizada de Telemetría (.XML, .CSV, .XLSX).
"""

from __future__ import annotations

import io
import xml.etree.ElementTree as ET
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import BinaryIO, List, Tuple, Union

import numpy as np
import pandas as pd

from src.calendar_service import annotate_special_days
from src.weather_service import WeatherEnrichmentInfo, enrich_with_automatic_weather


TIMESTAMP_CANDIDATES = [
    "timestamp", "fecha_hora", "fechahora", "datetime", "marca_temporal",
    "fecha_medicion", "reading_time", "period_start", "ts", "fecha", "date", "time",
]
DATE_ONLY_CANDIDATES = ["fecha", "date", "dia", "day"]
TIME_ONLY_CANDIDATES = ["hora", "time", "hour", "horario"]
KWH_CANDIDATES = [
    "kwh", "consumo_kwh", "energia_kwh", "demanda_kwh", "energy_kwh",
    "consumo", "energia", "demanda", "lectura", "medicion", "valor", "value",
    "consumo_wh", "energia_wh", "wh", "active_energy",
]
TEMP_CANDIDATES = ["temperatura_c", "temperatura", "temp_c", "temp", "temperature", "t_amb"]


@dataclass
class ETLQualityReport:
    source_format: str
    raw_rows: int
    clean_rows: int
    duplicates_removed: int
    missing_kwh_imputed: int
    temperature_imputed: bool
    start_iso: str
    end_iso: str
    coverage_days: float
    has_ground_truth: bool
    transformation_log: List[str] = field(default_factory=list)
    weather_info: WeatherEnrichmentInfo | None = None


def _strip_ns(tag: str) -> str:
    if "}" in tag:
        return tag.split("}", 1)[1]
    return tag


def _parse_xml_to_dataframe(raw_bytes: bytes) -> pd.DataFrame:
    root = ET.fromstring(raw_bytes)
    candidates: list[Tuple[str, ET.Element]] = []
    for elem in root.iter():
        has_attrs = len(elem.attrib) >= 2
        leaf_children = [c for c in elem if len(c) == 0 and (c.text is not None and c.text.strip() != "")]
        if len(leaf_children) >= 2 or has_attrs:
            candidates.append((_strip_ns(elem.tag), elem))

    if not candidates:
        raise ValueError("El archivo XML no contiene nodos de registros con campos de fecha y consumo.")

    tag_counts = Counter(tag for tag, _ in candidates)
    record_tag, _ = tag_counts.most_common(1)[0]

    rows = []
    for tag, elem in candidates:
        if tag != record_tag:
            continue
        row: dict[str, str] = {}
        for k, v in elem.attrib.items():
            row[_strip_ns(k)] = v.strip()
        for child in elem:
            cname = _strip_ns(child.tag)
            if len(child) == 0:
                if child.text and child.text.strip():
                    row[cname] = child.text.strip()
                elif child.attrib:
                    for ak, av in child.attrib.items():
                        row[f"{cname}_{_strip_ns(ak)}"] = av.strip()
            else:
                for sub in child:
                    if sub.text and sub.text.strip():
                        row[f"{cname}_{_strip_ns(sub.tag)}"] = sub.text.strip()
        if row:
            rows.append(row)

    if not rows:
        raise ValueError("No se pudieron extraer filas válidas del archivo XML.")

    return pd.DataFrame(rows)


def _find_column(columns: list[str], candidates: list[str]) -> str | None:
    lower_map = {str(c).strip().lower(): c for c in columns}
    for cand in candidates:
        if cand in lower_map:
            return lower_map[cand]
    for cand in candidates:
        for low, orig in lower_map.items():
            if cand in low:
                return orig
    return None


def _parse_numeric_series(series: pd.Series) -> pd.Series:
    if pd.api.types.is_numeric_dtype(series):
        return pd.to_numeric(series, errors="coerce")
    cleaned = (
        series.astype(str)
        .str.strip()
        .str.replace(" ", "", regex=False)
        .str.replace(",", ".", regex=False)
    )
    return pd.to_numeric(cleaned, errors="coerce")


def _read_csv_flexible(raw_bytes: bytes) -> pd.DataFrame:
    for enc in ("utf-8-sig", "utf-8", "latin-1"):
        for sep in (",", ";", "\t"):
            try:
                df = pd.read_csv(io.BytesIO(raw_bytes), sep=sep, encoding=enc)
                if df.shape[1] >= 2:
                    return df
            except Exception:
                continue
    return pd.read_csv(io.BytesIO(raw_bytes))


def load_raw_telemetry(
    source: Union[str, Path, BinaryIO, pd.DataFrame],
    filename: str | None = None,
) -> Tuple[pd.DataFrame, str]:
    if isinstance(source, pd.DataFrame):
        return source.copy(), "DATAFRAME"

    if isinstance(source, (str, Path)):
        path = Path(source)
        suffix = path.suffix.lower()
        if suffix == ".xml":
            return _parse_xml_to_dataframe(path.read_bytes()), "XML"
        if suffix in (".xlsx", ".xls"):
            return pd.read_excel(path), "XLSX"
        return _read_csv_flexible(path.read_bytes()), "CSV"

    name = (filename or getattr(source, "name", "")).lower()
    raw_bytes = source.read()
    if hasattr(source, "seek"):
        source.seek(0)

    if name.endswith(".xml") or raw_bytes.lstrip().startswith(b"<"):
        return _parse_xml_to_dataframe(raw_bytes), "XML"
    if name.endswith((".xlsx", ".xls")):
        return pd.read_excel(io.BytesIO(raw_bytes)), "XLSX"
    return _read_csv_flexible(raw_bytes), "CSV"


def run_etl_pipeline(
    source: Union[str, Path, BinaryIO, pd.DataFrame],
    filename: str | None = None,
    fetch_live_weather: bool = True,
) -> Tuple[pd.DataFrame, ETLQualityReport]:
    df_raw, source_fmt = load_raw_telemetry(source, filename=filename)
    raw_rows = len(df_raw)
    logs: List[str] = [f"Formato detectado y parseado automáticamente: **{source_fmt}** ({raw_rows:,} registros).".replace(",", ".")]

    if raw_rows == 0:
        raise ValueError("El archivo cargado no contiene registros.")

    cols = [str(c) for c in df_raw.columns]
    df_raw.columns = cols

    date_col = _find_column(cols, DATE_ONLY_CANDIDATES)
    time_col = _find_column(cols, TIME_ONLY_CANDIDATES)
    ts_col = _find_column(cols, TIMESTAMP_CANDIDATES)

    df = pd.DataFrame()
    if date_col and time_col and date_col != time_col:
        combined = df_raw[date_col].astype(str).str.strip() + " " + df_raw[time_col].astype(str).str.strip()
        df["timestamp"] = pd.to_datetime(combined, errors="coerce")
        logs.append(f"Campos separados `{date_col}` + `{time_col}` unificados automáticamente a ISO 8601.")
    elif ts_col is not None:
        df["timestamp"] = pd.to_datetime(df_raw[ts_col], errors="coerce")
        logs.append(f"Campo temporal `{ts_col}` normalizado a ISO 8601.")
    else:
        raise ValueError(f"No se encontró un campo de fecha/hora en el archivo {source_fmt}. Campos detectados: {cols}.")

    kwh_col = _find_column(cols, KWH_CANDIDATES)
    if kwh_col is None:
        raise ValueError(f"No se encontró un campo de consumo eléctrico (kWh/Wh) en el archivo {source_fmt}. Campos detectados: {cols}.")

    kwh_vals = _parse_numeric_series(df_raw[kwh_col])
    kwh_col_low = kwh_col.lower()
    if ("wh" in kwh_col_low) and ("kwh" not in kwh_col_low):
        kwh_vals = kwh_vals / 1000.0
        logs.append(f"Campo `{kwh_col}` convertido automáticamente de **Wh a kWh** (÷ 1.000).")
    else:
        logs.append(f"Campo de demanda `{kwh_col}` mapeado automáticamente a `kwh`.")

    df["kwh"] = kwh_vals

    temp_col = _find_column(cols, TEMP_CANDIDATES)
    temp_imputed = temp_col is None
    if temp_col is not None:
        df["temperatura_c"] = _parse_numeric_series(df_raw[temp_col])
        logs.append(f"Temperatura `{temp_col}` detectada; se complementará automáticamente con humedad, sensación térmica y estado del tiempo.")
    else:
        df["temperatura_c"] = np.nan
        logs.append("Sin columna de clima en el archivo: se asociarán automáticamente temperatura, humedad, sensación térmica y estado del tiempo de Barranquilla.")

    has_ground_truth = "is_injected_anomaly" in df_raw.columns
    if has_ground_truth:
        df["is_injected_anomaly"] = pd.to_numeric(df_raw["is_injected_anomaly"], errors="coerce").fillna(0).astype(int)
        df["injected_type"] = df_raw.get("injected_type", "Normal").fillna("Normal").astype(str)
        df["injected_severity"] = df_raw.get("injected_severity", "Normal").fillna("Normal").astype(str)

    df = df.dropna(subset=["timestamp"]).copy()
    if df.empty:
        raise ValueError("No se pudieron interpretar marcas temporales válidas tras la transformación.")

    before_dedup = len(df)
    df = df.sort_values("timestamp").drop_duplicates(subset=["timestamp"], keep="last").reset_index(drop=True)
    duplicates_removed = before_dedup - len(df)

    df.loc[df["kwh"] < 0, "kwh"] = np.nan
    missing_kwh_before = int(df["kwh"].isna().sum())
    if missing_kwh_before > 0:
        df_idx = df.set_index("timestamp")
        df_idx["kwh"] = df_idx["kwh"].interpolate(method="time", limit=6)
        df_idx["kwh"] = df_idx["kwh"].fillna(df_idx["kwh"].median())
        df = df_idx.reset_index()
        logs.append(f"Se imputaron automáticamente {missing_kwh_before} registros faltantes de consumo.")

    df, weather_info = enrich_with_automatic_weather(df, fetch_live=fetch_live_weather)
    logs.append(f"Clima asociado automáticamente: **{weather_info.source_summary}**.")

    df = annotate_special_days(df)
    n_hol_days = int(df.loc[df["is_holiday_co"] == 1, "date"].nunique())
    n_wknd_days = int(df.loc[(df["is_weekend"] == 1) & (df["is_holiday_co"] == 0), "date"].nunique())
    logs.append(f"Calendario Colombia aplicado: **{n_hol_days} festivos oficiales** y **{n_wknd_days} días de fin de semana** identificados.")

    ts_index = pd.DatetimeIndex(df["timestamp"])
    df["timestamp_iso"] = ts_index.strftime("%Y-%m-%dT%H:%M:%S")
    df["year_month"] = ts_index.strftime("%Y-%m")
    df["hour"] = ts_index.hour
    df["month"] = ts_index.month

    df["is_peak_hour"] = ((df["hour"] >= 18) & (df["hour"] <= 22)).astype(int)
    df["is_overnight"] = ((df["hour"] >= 1) & (df["hour"] <= 5)).astype(int)

    df["sin_hour"] = np.sin(2 * np.pi * df["hour"] / 24.0)
    df["cos_hour"] = np.cos(2 * np.pi * df["hour"] / 24.0)
    df["sin_dow"] = np.sin(2 * np.pi * df["day_of_week"] / 7.0)
    df["cos_dow"] = np.cos(2 * np.pi * df["day_of_week"] / 7.0)
    df["sin_month"] = np.sin(2 * np.pi * df["month"] / 12.0)
    df["cos_month"] = np.cos(2 * np.pi * df["month"] / 12.0)

    coverage_days = max(1.0, (ts_index.max() - ts_index.min()).total_seconds() / 86400.0)
    report = ETLQualityReport(
        source_format=source_fmt,
        raw_rows=raw_rows,
        clean_rows=len(df),
        duplicates_removed=duplicates_removed,
        missing_kwh_imputed=missing_kwh_before,
        temperature_imputed=temp_imputed,
        start_iso=df["timestamp_iso"].iloc[0],
        end_iso=df["timestamp_iso"].iloc[-1],
        coverage_days=round(coverage_days, 1),
        has_ground_truth=has_ground_truth,
        transformation_log=logs,
        weather_info=weather_info,
    )
    return df, report
