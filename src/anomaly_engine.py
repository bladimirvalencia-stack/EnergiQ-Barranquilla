"""
Motor de Inteligencia Artificial No Supervisada (Isolation Forest + Rolling Z-Score).
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import RobustScaler


MODEL_FEATURES = [
    "z_score",
    "residual_kwh",
    "ratio_vs_baseline",
]


@dataclass
class ModelMetadata:
    model_path: str
    model_size_kb: float
    inference_time_ms: float
    n_samples: int
    contamination: float
    n_estimators: int


@dataclass
class ValidationMetrics:
    precision: float
    recall: float
    f1_score: float
    accuracy: float
    roc_auc: float
    tp: int
    fp: int
    tn: int
    fn: int
    by_type_recall: Dict[str, float]
    fpr: float = 0.0


def _compute_hour_conditioned_baseline(df: pd.DataFrame, window_days: int = 28) -> pd.DataFrame:
    out = df.copy()
    n = len(out)

    expected = np.zeros(n, dtype=float)
    sigma = np.zeros(n, dtype=float)
    p90_hour = np.zeros(n, dtype=float)

    thermal_col = "sensacion_termica_c" if "sensacion_termica_c" in out.columns else "temperatura_c"
    threshold_c = 29.0 if thermal_col == "sensacion_termica_c" else 27.5
    cool_excess = np.maximum(0.0, out[thermal_col].to_numpy() - threshold_c)

    for (_, _), grp_idx in out.groupby(["hour", "is_non_working"]).groups.items():
        idx = np.sort(grp_idx.to_numpy())
        vals = out.loc[idx, "kwh"].to_numpy()
        temp_x = cool_excess[idx]

        slope = 0.0
        if len(vals) >= 24 and np.std(temp_x) > 0.2:
            p10, p90 = np.percentile(vals, [10, 90])
            inliers = (vals >= p10) & (vals <= p90)
            if inliers.sum() >= 12 and np.std(temp_x[inliers]) > 0.15:
                cov = np.cov(temp_x[inliers], vals[inliers])[0, 1]
                var = np.var(temp_x[inliers])
                slope = float(max(0.0, cov / max(var, 1e-6)))

        vals_temp_adj = vals - slope * temp_x
        s = pd.Series(vals_temp_adj)

        roll_med = s.rolling(window=window_days, min_periods=5, center=True).median()
        global_med = float(np.median(vals_temp_adj))
        roll_med = roll_med.fillna(global_med)

        exp_vals = np.maximum(0.1, roll_med.to_numpy() + slope * temp_x)

        resid = pd.Series(vals - exp_vals)
        roll_mad = resid.abs().rolling(window=window_days, min_periods=5, center=True).median()
        global_mad = float(np.median(np.abs(vals - exp_vals)))
        roll_sigma = 1.4826 * roll_mad.fillna(global_mad)

        min_sigma = np.maximum(0.035 * exp_vals, 0.08)
        robust_sigma = np.maximum(roll_sigma.to_numpy(), min_sigma)

        expected[idx] = exp_vals
        sigma[idx] = robust_sigma
        p90_hour[idx] = float(np.percentile(vals, 90))

    out["expected_kwh"] = np.round(expected, 3)
    out["sigma_kwh"] = np.round(sigma, 4)
    out["lower_band_kwh"] = np.round(np.maximum(0.0, expected - 1.5 * sigma), 3)
    out["upper_band_kwh"] = np.round(expected + 1.5 * sigma, 3)
    out["residual_kwh"] = np.round(out["kwh"] - out["expected_kwh"], 3)
    out["z_score"] = np.round((out["kwh"] - out["expected_kwh"]) / out["sigma_kwh"], 3)
    out["ratio_vs_baseline"] = np.round(out["kwh"] / np.maximum(out["expected_kwh"], 0.1), 3)
    out["p90_hour_kwh"] = np.round(p90_hour, 3)
    return out


def _classify_severity(df: pd.DataFrame) -> pd.Series:
    z = df["z_score"]
    above_expected = (df["kwh"] > df["expected_kwh"]) & (z > 0)
    is_overnight = df["is_overnight"] == 1
    is_peak = df["is_peak_hour"] == 1
    ratio = df["ratio_vs_baseline"]
    if_flag = df["iforest_flag"] == 1

    cond_critica = above_expected & ((z >= 3.0) | (is_overnight & (ratio > 2.5)))
    cond_moderada = above_expected & (~cond_critica) & if_flag & (
        ((z >= 2.0) & (z < 3.0))
        | (is_peak & (df["kwh"] > df["p90_hour_kwh"]) & (z >= 1.5))
    )
    cond_leve = above_expected & (~cond_critica) & (~cond_moderada) & if_flag & (z >= 1.5) & (z < 3.0)

    severity = np.select(
        [cond_critica, cond_moderada, cond_leve],
        ["Crítica", "Moderada", "Leve"],
        default="Normal",
    )
    return pd.Series(severity, index=df.index, name="severidad")


def run_anomaly_detection(
    df_etl: pd.DataFrame,
    contamination: float = 0.05,
    n_estimators: int = 150,
    model_path: str | Path | None = None,
    random_state: int = 42,
) -> Tuple[pd.DataFrame, ModelMetadata]:
    t0 = time.perf_counter()

    df = _compute_hour_conditioned_baseline(df_etl)
    X = np.column_stack([
        np.maximum(0.0, df["z_score"].to_numpy()),
        np.maximum(0.0, df["residual_kwh"].to_numpy()),
        np.maximum(1.0, df["ratio_vs_baseline"].to_numpy()),
    ])
    X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)

    pipeline = Pipeline(
        steps=[
            ("scaler", RobustScaler()),
            (
                "iforest",
                IsolationForest(
                    n_estimators=n_estimators,
                    contamination=float(np.clip(contamination, 0.005, 0.25)),
                    max_samples="auto",
                    random_state=random_state,
                    n_jobs=-1,
                ),
            ),
        ]
    )

    pipeline.fit(X)
    raw_preds = pipeline.predict(X)
    decision_scores = pipeline.decision_function(X)

    above_expected = (df["kwh"] > df["expected_kwh"]) & (df["z_score"] > 0)
    df["iforest_flag"] = ((raw_preds == -1) & above_expected).astype(int)
    df["anomaly_score"] = np.where(
        above_expected,
        np.round(-decision_scores, 4),
        np.round(np.minimum(-decision_scores, -0.1), 4),
    )

    df["severidad"] = _classify_severity(df)
    df["is_anomaly"] = (df["severidad"] != "Normal").astype(int)

    if model_path is None:
        model_path = Path(__file__).resolve().parent.parent / "models" / "isolation_forest_baq.joblib"
    else:
        model_path = Path(model_path)
    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, model_path, compress=3)

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    size_kb = model_path.stat().st_size / 1024.0

    metadata = ModelMetadata(
        model_path=str(model_path),
        model_size_kb=round(size_kb, 1),
        inference_time_ms=round(elapsed_ms, 1),
        n_samples=len(df),
        contamination=contamination,
        n_estimators=n_estimators,
    )
    return df, metadata


def evaluate_model(df_scored: pd.DataFrame) -> Optional[ValidationMetrics]:
    if "is_injected_anomaly" not in df_scored.columns:
        return None

    y_true = df_scored["is_injected_anomaly"].astype(int).to_numpy()
    if y_true.sum() == 0 or y_true.sum() == len(y_true):
        return None

    y_pred = df_scored["is_anomaly"].astype(int).to_numpy()
    combined_score = (
        df_scored["anomaly_score"].to_numpy()
        + 0.35 * np.maximum(0.0, df_scored["z_score"].to_numpy())
    )

    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()

    by_type: Dict[str, float] = {}
    if "injected_type" in df_scored.columns:
        inj_df = df_scored[df_scored["is_injected_anomaly"] == 1]
        for atype, grp in inj_df.groupby("injected_type"):
            if str(atype) != "Normal" and len(grp) > 0:
                by_type[str(atype)] = round(float(grp["is_anomaly"].mean()), 4)

    return ValidationMetrics(
        precision=round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        recall=round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
        f1_score=round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
        accuracy=round(float(accuracy_score(y_true, y_pred)), 4),
        roc_auc=round(float(roc_auc_score(y_true, combined_score)), 4),
        tp=int(tp),
        fp=int(fp),
        tn=int(tn),
        fn=int(fn),
        by_type_recall=by_type,
        fpr=round(float(fp / max(1, fp + tn)), 4),
    )
