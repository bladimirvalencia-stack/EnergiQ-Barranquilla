"""
Generador del Corpus Calibrado de Barranquilla (8.760 registros horarios / 365 días).

Calibra la curva de demanda eléctrica residencial multifamiliar (estratos 3 y 4)
con base en:
- Perfiles horarios residenciales de la Región Caribe (SiMEM / XM).
- Perfil climático horario de Barranquilla, Atlántico (IDEAM - Estación Ernesto Cortissoz).
- Calendario de festivos oficiales de Colombia (Ley Emiliani y fechas fijas).
- Protocolo de inyección controlada de anomalías (~5% de las horas) para validación científica.
"""

from __future__ import annotations

from pathlib import Path
from typing import Tuple

import numpy as np
import pandas as pd

try:
    import holidays as _holidays_lib
except ImportError:
    _holidays_lib = None


def _get_colombia_holidays(year: int) -> set:
    if _holidays_lib is not None:
        co_holidays = _holidays_lib.country_holidays("CO", years=[year])
        return set(co_holidays.keys())
    fixed = [
        f"{year}-01-01", f"{year}-05-01", f"{year}-07-20",
        f"{year}-08-07", f"{year}-12-08", f"{year}-12-25",
    ]
    return {pd.Timestamp(d).date() for d in fixed}


def _ideam_barranquilla_temperature(timestamps: pd.DatetimeIndex, rng: np.random.Generator) -> np.ndarray:
    day_of_year = timestamps.dayofyear.to_numpy()
    hour = timestamps.hour.to_numpy()

    seasonal = 28.2 - 1.3 * np.cos(2 * np.pi * (day_of_year - 45) / 365.0)
    diurnal = 3.8 * np.sin(2 * np.pi * (hour - 8) / 24.0)

    n = len(timestamps)
    synoptic = np.zeros(n)
    val = 0.0
    for i in range(n):
        val = 0.985 * val + rng.normal(0.0, 0.22)
        synoptic[i] = val

    noise = rng.normal(0.0, 0.35, size=n)
    temp = seasonal + diurnal + synoptic + noise
    return np.clip(np.round(temp, 2), 22.0, 38.5)


def generate_barranquilla_dataset(
    year: int = 2025,
    num_units: int = 20,
    anomaly_rate: float = 0.05,
    seed: int = 42,
    save_path: str | Path | None = None,
) -> pd.DataFrame:
    rng = np.random.default_rng(seed)

    start = pd.Timestamp(f"{year}-01-01 00:00:00")
    timestamps = pd.date_range(start=start, periods=8760, freq="h")
    n = len(timestamps)

    co_holidays = _get_colombia_holidays(year)
    hour = timestamps.hour.to_numpy()
    dow = timestamps.dayofweek.to_numpy()
    is_weekend = (dow >= 5).astype(int)
    is_holiday = np.array([1 if ts.date() in co_holidays else 0 for ts in timestamps], dtype=int)
    is_non_working = ((is_weekend == 1) | (is_holiday == 1)).astype(int)

    temperatura_c = _ideam_barranquilla_temperature(timestamps, rng)

    weekday_profile = np.array([
        0.11, 0.09, 0.08, 0.08, 0.09, 0.12,
        0.18, 0.21, 0.19, 0.17, 0.18, 0.20,
        0.23, 0.24, 0.23, 0.22, 0.23, 0.26,
        0.32, 0.36, 0.38, 0.35, 0.28, 0.18,
    ])

    weekend_profile = np.array([
        0.12, 0.10, 0.09, 0.08, 0.08, 0.10,
        0.13, 0.16, 0.20, 0.22, 0.24, 0.26,
        0.28, 0.29, 0.28, 0.27, 0.26, 0.28,
        0.32, 0.35, 0.36, 0.34, 0.28, 0.19,
    ])

    base_per_unit = np.where(is_non_working == 1, weekend_profile[hour], weekday_profile[hour])
    occupancy_weight = np.where((hour >= 12) & (hour <= 23), 1.0, 0.35)
    cooling_excess = np.maximum(0.0, temperatura_c - 27.5) * 0.016 * occupancy_weight

    clean_kwh = (base_per_unit + cooling_excess) * num_units
    natural_noise = rng.normal(0.0, 0.045 * clean_kwh)
    kwh = np.maximum(0.5, clean_kwh + natural_noise)

    is_injected = np.zeros(n, dtype=int)
    injected_type = np.full(n, "Normal", dtype=object)
    injected_severity = np.full(n, "Normal", dtype=object)

    target_anomalies = int(round(n * anomaly_rate))
    n_critica = int(round(target_anomalies * 0.28))
    n_moderada = int(round(target_anomalies * 0.42))
    n_leve = target_anomalies - n_critica - n_moderada

    occupied = np.zeros(n, dtype=bool)
    occupied[:168] = True

    crit_count = 0
    overnight_days = rng.choice(np.arange(10, 360), size=22, replace=False)
    for d in overnight_days:
        if crit_count >= int(n_critica * 0.65):
            break
        start_h = d * 24 + int(rng.integers(1, 3))
        duration = int(rng.integers(3, 5))
        for idx in range(start_h, min(start_h + duration, d * 24 + 6)):
            if not occupied[idx] and crit_count < n_critica:
                factor = rng.uniform(2.75, 3.60)
                kwh[idx] = clean_kwh[idx] * factor
                is_injected[idx] = 1
                injected_type[idx] = "Consumo basal nocturno > 250%"
                injected_severity[idx] = "Crítica"
                occupied[idx] = True
                crit_count += 1

    crit_candidates = np.where((~occupied) & (hour >= 7) & (hour <= 22))[0]
    remaining_crit = n_critica - crit_count
    if remaining_crit > 0 and len(crit_candidates) >= remaining_crit:
        chosen = rng.choice(crit_candidates, size=remaining_crit, replace=False)
        for idx in chosen:
            factor = rng.uniform(1.38, 1.65)
            kwh[idx] = clean_kwh[idx] * factor
            is_injected[idx] = 1
            injected_type[idx] = "Pico crítico extremo (>3σ)"
            injected_severity[idx] = "Crítica"
            occupied[idx] = True
            crit_count += 1

    mod_count = 0
    peak_candidates = np.where((~occupied) & (hour >= 18) & (hour <= 22))[0]
    n_mod_peak = int(n_moderada * 0.70)
    if len(peak_candidates) >= n_mod_peak:
        chosen_peak = rng.choice(peak_candidates, size=n_mod_peak, replace=False)
        for idx in chosen_peak:
            factor = rng.uniform(1.16, 1.24)
            kwh[idx] = clean_kwh[idx] * factor
            is_injected[idx] = 1
            injected_type[idx] = "Sobrecarga térmica hora punta (18:00-22:00)"
            injected_severity[idx] = "Moderada"
            occupied[idx] = True
            mod_count += 1

    mod_other_candidates = np.where((~occupied) & (hour >= 9) & (hour <= 17))[0]
    remaining_mod = n_moderada - mod_count
    if remaining_mod > 0 and len(mod_other_candidates) >= remaining_mod:
        chosen_mod = rng.choice(mod_other_candidates, size=remaining_mod, replace=False)
        for idx in chosen_mod:
            factor = rng.uniform(1.14, 1.21)
            kwh[idx] = clean_kwh[idx] * factor
            is_injected[idx] = 1
            injected_type[idx] = "Desviación moderada diurna"
            injected_severity[idx] = "Moderada"
            occupied[idx] = True
            mod_count += 1

    leve_candidates = np.where((~occupied) & (hour >= 7) & (hour <= 17))[0]
    if len(leve_candidates) >= n_leve:
        chosen_leve = rng.choice(leve_candidates, size=n_leve, replace=False)
        for idx in chosen_leve:
            factor = rng.uniform(1.10, 1.135)
            kwh[idx] = clean_kwh[idx] * factor
            is_injected[idx] = 1
            injected_type[idx] = "Desviación puntual diurna (cargas auxiliares)"
            injected_severity[idx] = "Leve"
            occupied[idx] = True

    df = pd.DataFrame(
        {
            "timestamp": timestamps.strftime("%Y-%m-%dT%H:%M:%S"),
            "kwh": np.round(kwh, 3),
            "temperatura_c": temperatura_c,
            "is_injected_anomaly": is_injected,
            "injected_type": injected_type,
            "injected_severity": injected_severity,
        }
    )

    if save_path is not None:
        out = Path(save_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(out, index=False)

    return df


def get_or_create_calibrated_dataset(
    base_dir: str | Path | None = None,
    num_units: int = 20,
    force_regenerate: bool = False,
) -> Tuple[pd.DataFrame, Path]:
    root = Path(base_dir) if base_dir else Path(__file__).resolve().parent.parent
    csv_path = root / "data" / "barranquilla_calibrado_8760h.csv"

    if csv_path.exists() and not force_regenerate:
        df = pd.read_csv(csv_path)
        return df, csv_path

    df = generate_barranquilla_dataset(num_units=num_units, save_path=csv_path)
    return df, csv_path
