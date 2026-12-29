"""
Plataforma Analítica Web de Auditoría Energética Residencial — Barranquilla, Atlántico.
"""

from __future__ import annotations

import calendar
import io
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

from src.anomaly_engine import evaluate_model, run_anomaly_detection
from src.calendar_service import DAY_NAMES_ES, build_special_days_analytics
from src.data_generator import get_or_create_calibrated_dataset
from src.etl_pipeline import run_etl_pipeline
from src.tariff_calculator import (
    CONSUMO_SUBSISTENCIA_KWH,
    DEFAULT_CU_COP,
    STRATUM_CONFIG,
    apply_tariff_and_diagnostics,
)
from src.weather_service import get_barranquilla_forecast

st.set_page_config(
    page_title="Auditoría Energética Residencial — Barranquilla",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded",
)

SEVERITY_COLORS = {
    "Leve": "#EAB308",
    "Moderada": "#F97316",
    "Crítica": "#DC2626",
    "Normal": "#0F172A",
}

DAY_TYPE_COLORS = {
    "Día Laboral": "#2563EB",
    "Fin de Semana": "#F97316",
    "Festivo Colombia": "#047857",
}

PLOTLY_CONFIG = {
    "displaylogo": False,
    "toImageButtonOptions": {"format": "png", "scale": 2},
}

MONTH_NAMES_ES = {
    1: "Enero", 2: "Febrero", 3: "Marzo", 4: "Abril",
    5: "Mayo", 6: "Junio", 7: "Julio", 8: "Agosto",
    9: "Septiembre", 10: "Octubre", 11: "Noviembre", 12: "Diciembre",
}

st.markdown(
    """
    <style>
    .hero-banner {
        background: linear-gradient(135deg, #FFFFFF 0%, #F8FAFC 65%, #ECFDF5 100%);
        border: 1px solid #CBD5E1;
        border-left: 4px solid #047857;
        border-radius: 12px;
        padding: 1.25rem 1.5rem;
        margin-bottom: 1.2rem;
    }
    .hero-title { font-size: 1.6rem; font-weight: 700; color: #0F172A; margin: 0; }
    .hero-sub { font-size: 0.94rem; color: #334155; margin-top: 0.35rem; margin-bottom: 0; }
    .badge-cost {
        display: inline-block;
        background: #ECFDF5;
        color: #047857;
        border: 1px solid #A7F3D0;
        border-radius: 999px;
        padding: 0.15rem 0.65rem;
        font-size: 0.78rem;
        font-weight: 600;
        margin-left: 0.5rem;
        vertical-align: middle;
    }
    div[data-testid="stMetric"] {
        background-color: #FFFFFF;
        border: 1px solid #CBD5E1;
        border-radius: 12px;
        padding: 0.85rem 1rem;
        box-shadow: 0 1px 2px rgba(15, 23, 42, 0.05);
    }
    </style>
    """,
    unsafe_allow_html=True,
)


def _fmt_cop(value: float) -> str:
    return f"$ {value:,.0f} COP".replace(",", ".")


def _apply_publication_style(
    fig: go.Figure,
    height: int = 400,
    show_xgrid: bool = True,
    show_ygrid: bool = True,
    margin: dict | None = None,
) -> go.Figure:
    axis_base = dict(
        showline=True,
        linewidth=1.3,
        linecolor="#1E293B",
        mirror=True,
        ticks="outside",
        tickcolor="#1E293B",
        ticklen=5,
        tickfont=dict(color="#1E293B", size=11),
        title_font=dict(color="#0F172A", size=13),
        zeroline=False,
    )
    fig.update_layout(
        template="plotly_white",
        paper_bgcolor="#FFFFFF",
        plot_bgcolor="#F8FAFC",
        font=dict(color="#0F172A", family="sans serif"),
        height=height,
        margin=margin if margin is not None else dict(l=55, r=25, t=45, b=50),
    )
    fig.update_xaxes(
        **axis_base,
        showgrid=show_xgrid,
        gridcolor="#CBD5E1",
        griddash="dot",
    )
    fig.update_yaxes(
        **axis_base,
        showgrid=show_ygrid,
        gridcolor="#CBD5E1",
        griddash="dot",
    )
    return fig


def _render_daily_profile_figure(
    df_day: pd.DataFrame,
    selected_severities: list[str],
    show_temp_overlay: bool,
) -> go.Figure:
    df_p = df_day.sort_values("timestamp").copy()
    hour_float = df_p["timestamp"].dt.hour + df_p["timestamp"].dt.minute / 60.0

    fig = make_subplots(specs=[[{"secondary_y": True}]])
    fig.add_trace(
        go.Scatter(
            x=hour_float,
            y=df_p["upper_band_kwh"],
            mode="lines",
            line=dict(color="rgba(16, 185, 129, 0.28)", width=1),
            showlegend=False,
            hoverinfo="skip",
        ),
        secondary_y=False,
    )
    fig.add_trace(
        go.Scatter(
            x=hour_float,
            y=df_p["lower_band_kwh"],
            mode="lines",
            line=dict(color="rgba(16, 185, 129, 0.28)", width=1),
            fill="tonexty",
            fillcolor="rgba(16, 185, 129, 0.18)",
            name="Banda esperada (μ ± 1,5σ)",
            hoverinfo="skip",
        ),
        secondary_y=False,
    )
    fig.add_trace(
        go.Scatter(
            x=hour_float,
            y=df_p["expected_kwh"],
            mode="lines",
            name="Mediana móvil horaria (kWh)",
            line=dict(color="#047857", width=2, dash="dash"),
            hovertemplate="Hora %{x:.1f}h<br>Esperado: <b>%{y:.2f} kWh</b><extra></extra>",
        ),
        secondary_y=False,
    )
    fig.add_trace(
        go.Scatter(
            x=hour_float,
            y=df_p["kwh"],
            mode="lines+markers",
            name="Telemetría observada (kWh)",
            line=dict(color="#0F172A", width=2.2),
            marker=dict(color="#0F172A", size=6.5, symbol="circle"),
            customdata=np.stack(
                [df_p["timestamp"].dt.strftime("%Y-%m-%d %H:%M"), df_p["expected_kwh"], df_p["z_score"], df_p["severidad"]],
                axis=-1,
            ),
            hovertemplate="<b>%{customdata[0]}</b><br>Observado: <b>%{y:.2f} kWh</b> | Esperado: %{customdata[1]:.2f} kWh<br>Z-Score: %{customdata[2]:+.2f} | Estado: %{customdata[3]}<extra></extra>",
        ),
        secondary_y=False,
    )

    sev_legend_specs = [
        ("Crítica", "Alerta Crítica (≥ 3,0σ / Valle > 250 %)"),
        ("Moderada", "Alerta Moderada (2,0–3,0σ)"),
        ("Leve", "Alerta Leve (1,5–2,0σ)"),
    ]
    for sev_label, legend_name in sev_legend_specs:
        if sev_label not in selected_severities:
            continue
        sub = df_p[df_p["severidad"] == sev_label]
        if sub.empty:
            continue
        sub_h = sub["timestamp"].dt.hour + sub["timestamp"].dt.minute / 60.0
        fig.add_trace(
            go.Scatter(
                x=sub_h,
                y=sub["kwh"],
                mode="markers",
                name=legend_name,
                marker=dict(
                    color=SEVERITY_COLORS[sev_label],
                    size=14,
                    symbol="circle",
                    line=dict(color="#FFFFFF", width=0.8),
                ),
                customdata=np.stack(
                    [
                        sub["timestamp"].dt.strftime("%Y-%m-%d %H:%M"),
                        sub["expected_kwh"],
                        sub["exceso_kwh"],
                        sub["z_score"],
                        sub["sensacion_termica_c"],
                        sub["causa_probable"],
                    ],
                    axis=-1,
                ),
                hovertemplate=(
                    "<b>%{customdata[0]}</b><br>"
                    "Observado: <b>%{y:.2f} kWh</b> | Esperado: %{customdata[1]:.2f} kWh<br>"
                    "Exceso: %{customdata[2]:.2f} kWh | Z-Score: %{customdata[3]:+.2f}<br>"
                    "Sensación térmica: %{customdata[4]:.1f} °C<br>"
                    "Diagnóstico: %{customdata[5]}<extra></extra>"
                ),
            ),
            secondary_y=False,
        )

    if show_temp_overlay:
        fig.add_trace(
            go.Scatter(
                x=hour_float,
                y=df_p["sensacion_termica_c"],
                mode="lines",
                name="Sensación Térmica (°C)",
                line=dict(color="#E11D48", width=1.6, dash="dot"),
                opacity=0.85,
            ),
            secondary_y=True,
        )

    _apply_publication_style(fig, height=440, show_xgrid=True, show_ygrid=True, margin=dict(l=60, r=25, t=30, b=55))
    fig.update_layout(
        legend=dict(
            x=0.015,
            y=0.98,
            xanchor="left",
            yanchor="top",
            bgcolor="rgba(255,255,255,0.94)",
            bordercolor="#CBD5E1",
            borderwidth=1,
            font=dict(color="#0F172A", size=11.5),
        ),
    )
    fig.update_xaxes(title_text="Hora del día (00:00 – 23:00)", dtick=2, range=[-0.6, 23.8])
    fig.update_yaxes(title_text="Energía activa horaria (kWh)", secondary_y=False)
    if show_temp_overlay:
        fig.update_yaxes(title_text="Sensación Térmica (°C)", secondary_y=True, showgrid=False, linecolor="#1E293B", tickfont=dict(color="#1E293B"))
    else:
        fig.update_yaxes(secondary_y=True, showgrid=False, showticklabels=False, showline=False)
    return fig


def _render_detector_and_severity_figure(
    val_metrics,
    n_samples: int,
    n_leve: int,
    n_mod: int,
    n_crit: int,
) -> go.Figure:
    n_total = n_leve + n_mod + n_crit
    sev_items = sorted(
        [
            ("Leve<br>(1,5–2,0σ)", n_leve, SEVERITY_COLORS["Leve"]),
            ("Crítica<br>(≥3,0σ / Valle)", n_crit, SEVERITY_COLORS["Crítica"]),
            ("Moderada<br>(2,0–3,0σ)", n_mod, SEVERITY_COLORS["Moderada"]),
        ],
        key=lambda item: item[1],
        reverse=True,
    )
    sev_labels = [x[0] for x in sev_items]
    sev_counts = [x[1] for x in sev_items]
    sev_colors = [x[2] for x in sev_items]
    sev_ymax = max(10, max(sev_counts) if sev_counts else 0) * 1.18

    title_sev = f"Distribución por Severidad (n = {n_total:,})".replace(",", ".")

    if val_metrics is not None:
        title_det = f"Desempeño del Detector ({n_samples:,} h)".replace(",", ".")
        fig = make_subplots(
            rows=1,
            cols=2,
            horizontal_spacing=0.14,
            subplot_titles=[title_det, title_sev],
        )

        det_labels = [
            "Exhaustividad<br>(Recall)",
            "Puntuación F1<br>(F1-Score)",
            "Precisión<br>(Precision)",
            "Falsos Pos.<br>(FPR)",
        ]
        det_vals = [
            val_metrics.recall * 100.0,
            val_metrics.f1_score * 100.0,
            val_metrics.precision * 100.0,
            val_metrics.fpr * 100.0,
        ]
        det_colors = ["#006837", "#0F172A", "#3B82F6", "#DC2626"]

        fig.add_trace(
            go.Bar(
                x=det_labels,
                y=det_vals,
                width=0.48,
                marker_color=det_colors,
                text=[f"{v:.2f}%" for v in det_vals],
                textposition="outside",
                textfont=dict(color="#0F172A", size=12),
                showlegend=False,
                hovertemplate="%{x}<br><b>%{y:.2f}%</b><extra></extra>",
            ),
            row=1,
            col=1,
        )
        fig.add_trace(
            go.Bar(
                x=sev_labels,
                y=sev_counts,
                width=0.48,
                marker_color=sev_colors,
                text=[f"{c}" for c in sev_counts],
                textposition="outside",
                textfont=dict(color="#0F172A", size=12),
                showlegend=False,
                hovertemplate="%{x}<br><b>%{y} eventos</b><extra></extra>",
            ),
            row=1,
            col=2,
        )

        _apply_publication_style(fig, height=420, show_xgrid=False, show_ygrid=True, margin=dict(l=55, r=25, t=60, b=70))
        fig.update_yaxes(title_text="Porcentaje (%)", range=[0, 115], dtick=20, row=1, col=1)
        fig.update_yaxes(title_text="Eventos detectados", range=[0, sev_ymax], row=1, col=2)
        for ann in fig.layout.annotations:
            ann.font = dict(color="#0F172A", size=14)
        return fig

    fig = go.Figure(
        data=[
            go.Bar(
                x=sev_labels,
                y=sev_counts,
                width=0.48,
                marker_color=sev_colors,
                text=[f"{c}" for c in sev_counts],
                textposition="outside",
                textfont=dict(color="#0F172A", size=12),
                showlegend=False,
                hovertemplate="%{x}<br><b>%{y} eventos</b><extra></extra>",
            )
        ]
    )
    _apply_publication_style(fig, height=400, show_xgrid=False, show_ygrid=True, margin=dict(l=55, r=25, t=55, b=70))
    fig.update_layout(title=dict(text=title_sev, x=0.5, font=dict(color="#0F172A", size=14)))
    fig.update_yaxes(title_text="Eventos detectados", range=[0, sev_ymax])
    return fig


def _build_excel_report(df_anomalies: pd.DataFrame, df_monthly: pd.DataFrame, df_special: pd.DataFrame, summary_dict: dict) -> bytes:
    output = io.BytesIO()
    with pd.ExcelWriter(output, engine="openpyxl") as writer:
        pd.DataFrame([{"Indicador": k, "Valor": v} for k, v in summary_dict.items()]).to_excel(writer, sheet_name="Resumen_Ejecutivo", index=False)
        df_monthly.to_excel(writer, sheet_name="Balance_Mensual_CREG", index=False)
        df_anomalies.to_excel(writer, sheet_name="Anomalias_Prescriptivas", index=False)
        df_special.to_excel(writer, sheet_name="Dias_Especiales_Calendario", index=False)
    output.seek(0)
    return output.getvalue()


def _sample_xml_bytes() -> bytes:
    return (
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        '<telemetria_edificio ciudad="Barranquilla">\n'
        "  <lectura><fecha>2025-01-01</fecha><hora>00:00:00</hora><consumo_wh>2650</consumo_wh></lectura>\n"
        "  <lectura><fecha>2025-01-01</fecha><hora>01:00:00</hora><consumo_wh>2200</consumo_wh></lectura>\n"
        "  <lectura><fecha>2025-01-01</fecha><hora>02:00:00</hora><consumo_wh>2050</consumo_wh></lectura>\n"
        "</telemetria_edificio>\n"
    ).encode("utf-8")


@st.cache_data(show_spinner=False)
def _load_excel_energiq_data() -> pd.DataFrame:
    return pd.read_csv(Path(__file__).resolve().parent / "data" / "consumo_kwh_solo_60min.csv")


@st.cache_data(show_spinner=False)
def _load_calibrated_data() -> pd.DataFrame:
    df, _ = get_or_create_calibrated_dataset(base_dir=Path(__file__).resolve().parent)
    return df


@st.cache_data(show_spinner=False, ttl=3600)
def _load_forecast_7d() -> pd.DataFrame:
    return get_barranquilla_forecast(days=7)


@st.cache_data(show_spinner=False)
def _execute_full_pipeline_from_bytes(
    dataset_key: str,
    raw_bytes: bytes | None,
    filename: str | None,
    contamination: float,
    estrato: int,
    num_units: int,
    cu_cop: float,
    fetch_live_weather: bool,
):
    if dataset_key == "excel_energiq":
        source = _load_excel_energiq_data()
        fname = "consumo_kwh_solo_60min.csv"
    elif dataset_key == "calibrated":
        source = _load_calibrated_data()
        fname = None
    else:
        source = io.BytesIO(raw_bytes)
        fname = filename

    df_etl, etl_report = run_etl_pipeline(source, filename=fname, fetch_live_weather=fetch_live_weather)
    df_scored, model_meta = run_anomaly_detection(
        df_etl,
        contamination=contamination,
        model_path=Path(__file__).resolve().parent / "models" / "isolation_forest_baq.joblib",
    )
    metrics = evaluate_model(df_scored)
    df_final, df_monthly, fin_summary = apply_tariff_and_diagnostics(
        df_scored, estrato=estrato, num_units=num_units, cu_cop_kwh=cu_cop,
    )
    return df_final, df_monthly, fin_summary, etl_report, model_meta, metrics


def _render_monthly_calendar_figure(daily_df: pd.DataFrame, year_month: str) -> go.Figure:
    sub = daily_df[daily_df["year_month"] == year_month].copy()
    year_int, month_int = map(int, year_month.split("-"))
    cal_matrix = calendar.monthcalendar(year_int, month_int)
    day_lookup = {pd.Timestamp(r["date"]).day: r for _, r in sub.iterrows()}

    z_vals, text_vals, hover_vals = [], [], []
    week_labels = [f"Sem {i + 1}" for i in range(len(cal_matrix))]

    for week in cal_matrix:
        z_row, t_row, h_row = [], [], []
        for d_num in week:
            if d_num == 0:
                z_row.append(np.nan); t_row.append(""); h_row.append("")
            elif d_num in day_lookup:
                rec = day_lookup[d_num]
                kwh_d = float(rec["kwh_dia"])
                z_row.append(kwh_d)
                tag = "🎉" if rec["tipo_dia"] == "Festivo Colombia" else ("🏖️" if rec["tipo_dia"] == "Fin de Semana" else "")
                anom_tag = " 🔴" if int(rec["criticas_dia"]) > 0 else ""
                t_row.append(f"<b>{d_num}</b> {tag}{anom_tag}<br>{kwh_d:.0f} kWh")
                fest_txt = f"<br>Festivo: <b>{rec['nombre_festivo']}</b>" if rec["nombre_festivo"] else ""
                h_row.append(
                    f"<b>{rec['date']} ({rec['dia_semana']})</b><br>"
                    f"Tipo: <b>{rec['tipo_dia']}</b>{fest_txt}<br>"
                    f"Consumo: <b>{kwh_d:.1f} kWh</b> | Anomalías: {int(rec['anomalias_dia'])}<br>"
                    f"Clima: {rec['temp_media_c']:.1f}°C | Humedad: {rec['humedad_media_pct']:.0f}% | Sensación: <b>{rec['sensacion_media_c']:.1f}°C</b><br>"
                    f"Estado: {rec['estado_predominante']}<br>"
                    f"Sobrecosto: <b>{_fmt_cop(float(rec['sobrecosto_cop_dia']))}</b>"
                )
            else:
                z_row.append(np.nan); t_row.append(f"{d_num}"); h_row.append(f"Día {d_num}: Sin lecturas")
        z_vals.append(z_row); text_vals.append(t_row); hover_vals.append(h_row)

    fig = go.Figure(
        data=go.Heatmap(
            z=z_vals,
            x=["Lunes", "Martes", "Miércoles", "Jueves", "Viernes", "Sábado", "Domingo"],
            y=week_labels,
            text=text_vals,
            texttemplate="%{text}",
            textfont=dict(size=12, color="#0F172A"),
            customdata=hover_vals,
            hovertemplate="%{customdata}<extra></extra>",
            colorscale="YlGn",
            colorbar=dict(title="kWh/día"),
            xgap=4,
            ygap=4,
        )
    )
    _apply_publication_style(fig, height=420, show_xgrid=False, show_ygrid=False, margin=dict(l=55, r=15, t=50, b=35))
    fig.update_layout(
        title=dict(
            text=f"Calendario Energético — {MONTH_NAMES_ES.get(month_int, month_int)} {year_int} (🎉 Festivo | 🏖️ Fin de semana | 🔴 Crítica)",
            font=dict(color="#0F172A", size=13),
        ),
        yaxis=dict(autorange="reversed"),
    )
    return fig


with st.sidebar:
    st.markdown("### ⚡ Configuración de Auditoría")
    data_mode = st.radio(
        "Fuente de telemetría horaria",
        options=[
            "Datos Excel EnergiQ Barranquilla (8.760 h)",
            "Subir telemetría (.XML / .CSV / .XLSX)",
            "Dataset Calibrado con Etiquetas (365 días)",
        ],
        index=0,
    )

    uploaded_file = None
    if data_mode == "Subir telemetría (.XML / .CSV / .XLSX)":
        uploaded_file = st.file_uploader(
            "Carga tu archivo XML, CSV o Excel",
            type=["xml", "csv", "xlsx", "xls"],
        )
        t_c1, t_c2 = st.columns(2)
        with t_c1:
            st.download_button("📥 XML", data=_sample_xml_bytes(), file_name="ejemplo_medidor_baq.xml", mime="application/xml", use_container_width=True)
        with t_c2:
            sample_csv = pd.DataFrame({"timestamp": ["2025-01-01T00:00:00", "2025-01-01T01:00:00", "2025-01-01T02:00:00"], "kwh": [2.65, 2.20, 2.05]})
            st.download_button("📥 CSV", data=sample_csv.to_csv(index=False).encode("utf-8"), file_name="plantilla_telemetria_baq.csv", mime="text/csv", use_container_width=True)

    st.divider()
    st.markdown("#### 🏢 Parámetros del Edificio (CREG / UPME)")
    estrato = st.selectbox("Estrato socioeconómico", options=[3, 4], format_func=lambda x: str(STRATUM_CONFIG[x]["label"]), index=0)
    num_units = st.number_input("Número de apartamentos (unidades)", min_value=1, max_value=500, value=20, step=1)
    cu_cop = st.number_input("Costo Unitario — CU ($COP / kWh)", min_value=400.0, max_value=2000.0, value=float(DEFAULT_CU_COP), step=10.0)

    st.divider()
    st.markdown("#### 🤖 Motor de IA y Clima Automático")
    contamination = st.slider("Sensibilidad Isolation Forest (contaminación)", min_value=0.01, max_value=0.15, value=0.055, step=0.005, format="%.3f")
    fetch_live_weather = st.toggle("Clima histórico/proyección en vivo (Barranquilla)", value=True)
    st.caption(f"📍 Estación Barranquilla (IDEAM Ernesto Cortissoz)\n\n📏 Tope Subsistencia: **{CONSUMO_SUBSISTENCIA_KWH:.0f} kWh/mes** por unidad.")


st.markdown(
    """
    <div class="hero-banner">
        <p class="hero-title">
            ⚡ Auditoría Energética Residencial Inteligente — Barranquilla
            <span class="badge-cost">MVP Coste $0 COP</span>
        </p>
        <p class="hero-sub">
            Transformación automática de <b>XML / CSV / XLSX</b>, clima automático <b>IDEAM</b> (calor, humedad y sensación térmica),
            calendario de <b>días especiales de Colombia</b>, IA (<b>Isolation Forest + Rolling Z-Score</b>) y regulación <b>CREG / UPME</b>.
        </p>
    </div>
    """,
    unsafe_allow_html=True,
)

raw_bytes = None
fname = None
if data_mode == "Subir telemetría (.XML / .CSV / .XLSX)":
    if uploaded_file is None:
        st.info("Sube un archivo `.xml`, `.csv` o `.xlsx` en el panel izquierdo o selecciona **Datos Excel EnergiQ Barranquilla (8.760 h)**.")
        st.stop()
    dataset_key = "upload"
    raw_bytes = uploaded_file.getvalue()
    fname = uploaded_file.name
elif data_mode == "Datos Excel EnergiQ Barranquilla (8.760 h)":
    dataset_key = "excel_energiq"
else:
    dataset_key = "calibrated"

with st.spinner("Transformando telemetría, asociando clima automático de Barranquilla, calendario Colombia e inferencia IA..."):
    try:
        df_full, df_monthly, fin_summary, etl_report, model_meta, val_metrics = _execute_full_pipeline_from_bytes(
            dataset_key=dataset_key,
            raw_bytes=raw_bytes, filename=fname, contamination=contamination,
            estrato=estrato, num_units=int(num_units), cu_cop=float(cu_cop),
            fetch_live_weather=fetch_live_weather,
        )
    except Exception as exc:
        st.error(f"Error en la transformación o procesamiento analítico: {exc}")
        st.stop()

with st.expander(f"⚙️ Transformación Automatizada ({etl_report.source_format}) y Enriquecimiento Climático — Ver detalle", expanded=(raw_bytes is not None)):
    for step_msg in etl_report.transformation_log:
        st.markdown(f"- {step_msg}")

min_date = df_full["timestamp"].min().date()
max_date = df_full["timestamp"].max().date()

f_col1, f_col2, f_col3 = st.columns([2, 2, 1.5])
with f_col1:
    date_range = st.date_input("Ventana de análisis", value=(min_date, max_date), min_value=min_date, max_value=max_date)
with f_col2:
    selected_severities = st.multiselect("Severidades visibles en gráficos y tabla", options=["Leve", "Moderada", "Crítica"], default=["Leve", "Moderada", "Crítica"])
with f_col3:
    show_temp_overlay = st.toggle("Superponer Sensación Térmica (°C)", value=False)

d_start, d_end = date_range if isinstance(date_range, tuple) and len(date_range) == 2 else (min_date, max_date)
df_view = df_full.loc[(df_full["timestamp"].dt.date >= d_start) & (df_full["timestamp"].dt.date <= d_end)].copy()
if df_view.empty:
    st.warning("No hay registros en el rango de fechas seleccionado.")
    st.stop()

view_total_kwh = float(df_view["kwh"].sum())
view_days = max(1.0, (df_view["timestamp"].max() - df_view["timestamp"].min()).total_seconds() / 86400.0)
view_monthly_per_unit = (view_total_kwh / max(1, int(num_units))) * (30.0 / view_days)
view_pct_subsistence = (view_monthly_per_unit / CONSUMO_SUBSISTENCIA_KWH) * 100.0

sev_counts_view = df_view["severidad"].value_counts()
n_leve, n_mod, n_crit = int(sev_counts_view.get("Leve", 0)), int(sev_counts_view.get("Moderada", 0)), int(sev_counts_view.get("Crítica", 0))
n_anom_total = n_leve + n_mod + n_crit
view_excess_kwh = float(df_view["exceso_kwh"].sum())
view_sobrecosto_cop = float(df_view["sobrecosto_cop"].sum())

sev_counts_full = df_full["severidad"].value_counts()
n_leve_full = int(sev_counts_full.get("Leve", 0))
n_mod_full = int(sev_counts_full.get("Moderada", 0))
n_crit_full = int(sev_counts_full.get("Crítica", 0))

k1, k2, k3, k4 = st.columns(4)
k1.metric("⚡ Consumo Acumulado", f"{view_total_kwh:,.0f} kWh".replace(",", "."), delta=f"{view_monthly_per_unit:.1f} kWh/mes por apto")
k2.metric("📏 Uso vs Umbral Subsistencia (173 kWh)", f"{view_pct_subsistence:.1f} %", delta=f"{view_pct_subsistence - 100.0:+.1f}% vs tope UPME", delta_color="inverse")
k3.metric("🚨 Anomalías Detectadas", f"{n_anom_total:,}".replace(",", "."), delta=f"🔴 {n_crit} Crít | 🟠 {n_mod} Mod | 🟡 {n_leve} Leve", delta_color="off")
k4.metric("💸 Sobrecosto Estimado por Anomalías", _fmt_cop(view_sobrecosto_cop), delta=f"{view_excess_kwh:,.1f} kWh en exceso".replace(",", "."), delta_color="inverse")

daily_df, special_sample_df, hourly_profile_df = build_special_days_analytics(df_view)

tab1, tab2, tab_cal, tab3, tab4, tab5 = st.tabs([
    "📈 Serie Temporal y Anomalías",
    "🌡️ Clima IDEAM y Proyección",
    "📅 Calendario y Días Especiales",
    "💰 Diagnóstico Prescriptivo y CREG",
    "🧪 Validación Científica (IA)",
    "🏗️ Arquitectura y ETL",
])

with tab1:
    st.subheader("Perfil Diario de 24 Horas — Banda Esperada y Alertas")
    st.caption(
        "Las alertas solo se activan cuando el consumo supera el valor esperado (consumos menores se consideran normales/ahorro): "
        "**Leve** (+1,5σ a +2,0σ), **Moderada** (+2,0σ a +3,0σ o sobrecarga punta > P90) y "
        "**Crítica** (≥ +3,0σ o consumo nocturno > 250%)."
    )

    df_view_dates = df_view.assign(_date_only=df_view["timestamp"].dt.date)
    day_stats = (
        df_view_dates.groupby("_date_only")
        .agg(
            alertas=("is_anomaly", "sum"),
            diversidad=("severidad", lambda s: int(s[s != "Normal"].nunique())),
            has_ov_crit=("severidad", lambda s: int(((s == "Crítica") & (df_view_dates.loc[s.index, "is_overnight"] == 1)).any())),
            has_pk_mod=("severidad", lambda s: int(((s == "Moderada") & (df_view_dates.loc[s.index, "is_peak_hour"] == 1)).any())),
        )
        .reset_index()
    )
    day_stats["clean_dist"] = (day_stats["alertas"] - 4).abs()
    day_stats["ideal_3"] = ((day_stats["diversidad"] == 3) & (day_stats["has_ov_crit"] == 1) & (day_stats["has_pk_mod"] == 1)).astype(int)
    available_days = sorted(day_stats["_date_only"].tolist())
    day_alert_map = dict(zip(day_stats["_date_only"], day_stats["alertas"]))
    best_day_row = day_stats.sort_values(
        by=["ideal_3", "diversidad", "has_ov_crit", "has_pk_mod", "clean_dist", "_date_only"],
        ascending=[False, False, False, False, True, True],
    ).iloc[0]
    default_day_idx = available_days.index(best_day_row["_date_only"])

    selected_day = st.selectbox(
        "Día para el perfil de 24 horas",
        options=available_days,
        index=default_day_idx,
        format_func=lambda d: f"{d.isoformat()} ({int(day_alert_map.get(d, 0))} {'alerta' if int(day_alert_map.get(d, 0)) == 1 else 'alertas'})",
    )
    df_day = df_view_dates[df_view_dates["_date_only"] == selected_day].drop(columns=["_date_only"])
    fig_day = _render_daily_profile_figure(df_day, selected_severities, show_temp_overlay)
    st.plotly_chart(fig_day, use_container_width=True, config=PLOTLY_CONFIG)

    st.divider()
    st.subheader("Serie Temporal Completa (μ ± 1,5σ)")
    fig_ts = make_subplots(specs=[[{"secondary_y": True}]])
    fig_ts.add_trace(go.Scatter(x=df_view["timestamp"], y=df_view["upper_band_kwh"], mode="lines", line=dict(color="rgba(16, 185, 129, 0.28)", width=0.8), showlegend=False, hoverinfo="skip"), secondary_y=False)
    fig_ts.add_trace(go.Scatter(x=df_view["timestamp"], y=df_view["lower_band_kwh"], mode="lines", line=dict(color="rgba(16, 185, 129, 0.28)", width=0.8), fill="tonexty", fillcolor="rgba(16, 185, 129, 0.18)", name="Banda esperada (μ ± 1,5σ)", hoverinfo="skip"), secondary_y=False)
    fig_ts.add_trace(go.Scatter(x=df_view["timestamp"], y=df_view["expected_kwh"], mode="lines", name="Mediana móvil horaria (kWh)", line=dict(color="#047857", width=1.4, dash="dash")), secondary_y=False)
    fig_ts.add_trace(go.Scatter(x=df_view["timestamp"], y=df_view["kwh"], mode="lines", name="Telemetría observada (kWh)", line=dict(color="#0F172A", width=1.3)), secondary_y=False)

    for sev_label, marker_size in [("Crítica", 10), ("Moderada", 8), ("Leve", 7)]:
        if sev_label not in selected_severities:
            continue
        sub = df_view[df_view["severidad"] == sev_label]
        if sub.empty:
            continue
        fig_ts.add_trace(
            go.Scatter(
                x=sub["timestamp"], y=sub["kwh"], mode="markers", name=f"Alerta {sev_label} ({len(sub)})",
                marker=dict(color=SEVERITY_COLORS[sev_label], size=marker_size, symbol="circle", line=dict(color="#FFFFFF", width=0.7)),
                customdata=np.stack([sub["expected_kwh"], sub["exceso_kwh"], sub["z_score"], sub["sobrecosto_cop"], sub["sensacion_termica_c"], sub["tipo_dia"], sub["causa_probable"]], axis=-1),
                hovertemplate="<b>%{x|%Y-%m-%d %H:%M}</b> (%{customdata[5]})<br>Real: <b>%{y:.2f} kWh</b> | Esperado: %{customdata[0]:.2f} kWh<br>Exceso: %{customdata[1]:.2f} kWh | Z-Score: %{customdata[2]:+.2f}<br>Sensación térmica: %{customdata[4]:.1f} °C | Sobrecosto: <b>$%{customdata[3]:,.0f} COP</b><br>Diagnóstico: %{customdata[6]}<extra></extra>",
            ),
            secondary_y=False,
        )

    if show_temp_overlay:
        fig_ts.add_trace(go.Scatter(x=df_view["timestamp"], y=df_view["sensacion_termica_c"], mode="lines", name="Sensación Térmica (°C)", line=dict(color="#E11D48", width=1.2, dash="dot"), opacity=0.8), secondary_y=True)

    _apply_publication_style(fig_ts, height=450, show_xgrid=True, show_ygrid=True, margin=dict(l=55, r=25, t=40, b=30))
    fig_ts.update_layout(
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0, font=dict(color="#0F172A")),
        xaxis=dict(
            rangeselector=dict(
                buttons=[
                    dict(count=7, label="7D", step="day", stepmode="backward"),
                    dict(count=30, label="30D", step="day", stepmode="backward"),
                    dict(count=90, label="90D", step="day", stepmode="backward"),
                    dict(step="all", label="Todo"),
                ],
                bgcolor="#F1F5F9",
                activecolor="#047857",
                font=dict(color="#0F172A"),
            ),
            rangeslider=dict(visible=True, thickness=0.06),
            type="date",
        ),
    )
    fig_ts.update_yaxes(title_text="Demanda Eléctrica (kWh)", secondary_y=False)
    if show_temp_overlay:
        fig_ts.update_yaxes(title_text="Sensación Térmica (°C)", secondary_y=True, showgrid=False)
    else:
        fig_ts.update_yaxes(secondary_y=True, showgrid=False, showticklabels=False, showline=False)
    st.plotly_chart(fig_ts, use_container_width=True, config=PLOTLY_CONFIG)

with tab2:
    st.subheader("Perfil Climático Automático Asociado — Barranquilla, Atlántico")
    w_info = etl_report.weather_info
    wc1, wc2, wc3, wc4 = st.columns(4)
    wc1.metric("🌡️ Temperatura Media", f"{df_view['temperatura_c'].mean():.1f} °C", delta=f"Máx {df_view['temperatura_c'].max():.1f} °C")
    wc2.metric("💧 Humedad Relativa Media", f"{df_view['humedad_pct'].mean():.1f} %", delta=f"Máx {df_view['humedad_pct'].max():.0f} %")
    wc3.metric("🔥 Sensación Térmica Media", f"{df_view['sensacion_termica_c'].mean():.1f} °C", delta=f"Pico {df_view['sensacion_termica_c'].max():.1f} °C")
    dom_weather = df_view["estado_tiempo"].mode().iloc[0] if not df_view.empty else "Despejado"
    wc4.metric("⛅ Estado Predominante", dom_weather, delta="Asociación automática")
    if w_info is not None:
        st.caption(f"Fuente climática automática: **{w_info.source_summary}** (Estación IDEAM Ernesto Cortissoz).")

    h_col1, h_col2 = st.columns([1.25, 1])
    with h_col1:
        st.markdown("##### Mapa de Calor Semanal (Día vs Hora)")
        heatmap_metric = st.radio("Métrica del mapa de calor", options=["Consumo Promedio (kWh)", "Sensación Térmica (°C)", "Conteo de Anomalías"], horizontal=True)
        df_hm = df_view.copy()
        df_hm["dia_nombre"] = df_hm["day_of_week"].map(DAY_NAMES_ES)
        day_order = ["Lunes", "Martes", "Miércoles", "Jueves", "Viernes", "Sábado", "Domingo"]
        if heatmap_metric == "Consumo Promedio (kWh)":
            piv, cscale, ctitle = df_hm.pivot_table(index="dia_nombre", columns="hour", values="kwh", aggfunc="mean").reindex(day_order), "YlGn", "kWh"
        elif heatmap_metric == "Sensación Térmica (°C)":
            piv, cscale, ctitle = df_hm.pivot_table(index="dia_nombre", columns="hour", values="sensacion_termica_c", aggfunc="mean").reindex(day_order), "YlOrRd", "°C"
        else:
            piv, cscale, ctitle = df_hm.pivot_table(index="dia_nombre", columns="hour", values="is_anomaly", aggfunc="sum").reindex(day_order), "OrRd", "Eventos"

        fig_hm = go.Figure(data=go.Heatmap(z=piv.values, x=[f"{h:02d}:00" for h in piv.columns], y=piv.index, colorscale=cscale, colorbar=dict(title=ctitle)))
        _apply_publication_style(fig_hm, height=380, show_xgrid=False, show_ygrid=False, margin=dict(l=70, r=15, t=20, b=50))
        fig_hm.update_xaxes(title_text="Hora (Colombia)")
        st.plotly_chart(fig_hm, use_container_width=True, config=PLOTLY_CONFIG)

    with h_col2:
        st.markdown("##### Demanda vs Sensación Térmica (Calor + Humedad)")
        corr_hi = float(df_view["kwh"].corr(df_view["sensacion_termica_c"]))
        st.caption(f"Correlación de Pearson sensación térmica–consumo: **r = {corr_hi:.3f}**")
        sample_plot = df_view if len(df_view) <= 3500 else df_view.sample(3500, random_state=42)
        fig_sc = px.scatter(sample_plot, x="sensacion_termica_c", y="kwh", color="severidad", color_discrete_map=SEVERITY_COLORS, opacity=0.68, labels={"sensacion_termica_c": "Sensación Térmica (°C)", "kwh": "Consumo (kWh)", "severidad": "Severidad"}, hover_data=["timestamp_iso", "temperatura_c", "humedad_pct", "estado_tiempo"])
        _apply_publication_style(fig_sc, height=380, show_xgrid=True, show_ygrid=True, margin=dict(l=55, r=15, t=30, b=50))
        fig_sc.update_layout(legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0))
        st.plotly_chart(fig_sc, use_container_width=True, config=PLOTLY_CONFIG)

    st.divider()
    st.subheader("🔮 Proyección Climática Automática de Barranquilla (Próximos 7 Días)")
    df_fc = _load_forecast_7d()
    fig_fc = make_subplots(specs=[[{"secondary_y": True}]])
    fig_fc.add_trace(go.Scatter(x=df_fc["timestamp"], y=df_fc["sensacion_termica_c"], name="Sensación Térmica (°C)", line=dict(color="#DC2626", width=2)), secondary_y=False)
    fig_fc.add_trace(go.Scatter(x=df_fc["timestamp"], y=df_fc["temperatura_c"], name="Temperatura (°C)", line=dict(color="#F97316", width=1.6, dash="dot")), secondary_y=False)
    fig_fc.add_trace(go.Scatter(x=df_fc["timestamp"], y=df_fc["humedad_pct"], name="Humedad (%)", line=dict(color="#2563EB", width=1.4), opacity=0.7), secondary_y=True)
    fig_fc.add_hline(y=38.0, line_dash="dash", line_color="#DC2626", annotation_text="Alerta Calor Extremo (38°C)", annotation_font_color="#DC2626", secondary_y=False)
    _apply_publication_style(fig_fc, height=320, show_xgrid=True, show_ygrid=True, margin=dict(l=55, r=55, t=35, b=40))
    fig_fc.update_layout(legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0))
    fig_fc.update_yaxes(title_text="Temperatura / Sensación (°C)", secondary_y=False)
    fig_fc.update_yaxes(title_text="Humedad Relativa (%)", secondary_y=True, range=[30, 100], showgrid=False)
    st.plotly_chart(fig_fc, use_container_width=True, config=PLOTLY_CONFIG)

with tab_cal:
    st.subheader("📅 Sistema de Calendario — Festivos de Colombia, Fines de Semana y Días Especiales")
    grp_tipo = daily_df.groupby("tipo_dia")["kwh_dia"].mean().to_dict()
    avg_lab, avg_fds, avg_fes = grp_tipo.get("Día Laboral", 0.0), grp_tipo.get("Fin de Semana", 0.0), grp_tipo.get("Festivo Colombia", 0.0)
    n_fes_days = int((daily_df["tipo_dia"] == "Festivo Colombia").sum())
    n_fds_days = int((daily_df["tipo_dia"] == "Fin de Semana").sum())

    ck1, ck2, ck3, ck4 = st.columns(4)
    ck1.metric("💼 Promedio Día Laboral", f"{avg_lab:.1f} kWh/día")
    ck2.metric("🏖️ Promedio Fin de Semana", f"{avg_fds:.1f} kWh/día", delta=f"{((avg_fds - avg_lab) / max(avg_lab, 1e-6) * 100):+.1f}% vs laboral" if avg_lab > 0 else None)
    ck3.metric("🎉 Promedio Festivo Colombia", f"{avg_fes:.1f} kWh/día", delta=f"{((avg_fes - avg_lab) / max(avg_lab, 1e-6) * 100):+.1f}% vs laboral" if avg_lab > 0 and avg_fes > 0 else "Sin festivos en rango")
    ck4.metric("📌 Muestra Días Especiales", f"{n_fes_days + n_fds_days} días", delta=f"{n_fes_days} festivos | {n_fds_days} fin de semana", delta_color="off")

    cal_col1, cal_col2 = st.columns([1.35, 1])
    with cal_col1:
        available_months = sorted(daily_df["year_month"].unique().tolist())
        selected_ym = st.selectbox("Seleccionar mes en el calendario", options=available_months, index=0)
        st.plotly_chart(_render_monthly_calendar_figure(daily_df, selected_ym), use_container_width=True, config=PLOTLY_CONFIG)
    with cal_col2:
        st.markdown("##### Curva Horaria Promedio: Laboral vs Días Especiales")
        fig_prof = px.line(hourly_profile_df, x="hour", y="kwh_promedio", color="tipo_dia", color_discrete_map=DAY_TYPE_COLORS, markers=True, labels={"hour": "Hora del día", "kwh_promedio": "Consumo Promedio (kWh)", "tipo_dia": "Tipo de Día"})
        _apply_publication_style(fig_prof, height=420, show_xgrid=True, show_ygrid=True, margin=dict(l=55, r=20, t=35, b=50))
        fig_prof.update_layout(xaxis=dict(dtick=2), legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0))
        st.plotly_chart(fig_prof, use_container_width=True, config=PLOTLY_CONFIG)

    st.divider()
    st.subheader("📋 Muestra Detallada de Días Especiales (Festivos y Fines de Semana)")
    special_filter = st.radio("Filtrar muestra de días especiales", options=["Todos los Días Especiales", "Solo Festivos de Colombia", "Solo Fines de Semana"], horizontal=True)
    df_sp_show = special_sample_df.copy()
    if special_filter == "Solo Festivos de Colombia":
        df_sp_show = df_sp_show[df_sp_show["tipo_dia"] == "Festivo Colombia"]
    elif special_filter == "Solo Fines de Semana":
        df_sp_show = df_sp_show[df_sp_show["tipo_dia"] == "Fin de Semana"]

    if df_sp_show.empty:
        st.info("No hay días especiales que coincidan con el filtro en la ventana actual.")
    else:
        sp_display = df_sp_show[["date", "dia_semana", "tipo_dia", "nombre_festivo", "kwh_dia", "temp_media_c", "humedad_media_pct", "sensacion_media_c", "estado_predominante", "anomalias_dia", "sobrecosto_cop_dia"]].rename(
            columns={"date": "Fecha", "dia_semana": "Día", "tipo_dia": "Categoría", "nombre_festivo": "Festivo Oficial (CO)", "kwh_dia": "Consumo (kWh)", "temp_media_c": "Temp (°C)", "humedad_media_pct": "Humedad (%)", "sensacion_media_c": "Sensación (°C)", "estado_predominante": "Estado Tiempo", "anomalias_dia": "Anomalías", "sobrecosto_cop_dia": "Sobrecosto ($COP)"}
        )
        st.dataframe(sp_display, use_container_width=True, hide_index=True, height=340, column_config={"Sobrecosto ($COP)": st.column_config.NumberColumn(format="$ %d")})
        st.download_button("📥 Exportar Muestra de Días Especiales (.CSV)", data=sp_display.to_csv(index=False).encode("utf-8-sig"), file_name="muestra_dias_especiales_baq.csv", mime="text/csv")

with tab3:
    st.subheader("Simulación de Consumo de Subsistencia (173 kWh/mes) y Pérdida de Subsidio")
    m_col1, m_col2 = st.columns([1.6, 1])
    with m_col1:
        bar_colors = ["#DC2626" if over else "#047857" for over in df_monthly["supera_subsistencia"]]
        fig_m = go.Figure(data=[go.Bar(x=df_monthly["year_month"], y=df_monthly["kwh_por_unidad"], marker_color=bar_colors, name="Consumo mensual por apartamento (kWh)")])
        fig_m.add_hline(y=CONSUMO_SUBSISTENCIA_KWH, line_dash="dash", line_color="#D97706", annotation_text="Tope Subsistencia UPME (173 kWh/mes)", annotation_position="top left", annotation_font_color="#D97706")
        _apply_publication_style(fig_m, height=350, show_xgrid=False, show_ygrid=True, margin=dict(l=55, r=20, t=35, b=50))
        fig_m.update_xaxes(title_text="Mes")
        fig_m.update_yaxes(title_text="kWh / mes / apartamento")
        st.plotly_chart(fig_m, use_container_width=True, config=PLOTLY_CONFIG)
    with m_col2:
        st.markdown("##### Impacto Regulatorio Anualizado (CREG / UPME)")
        exc_fmt = f"{fin_summary.excess_kwh_total:,.1f}".replace(",", "_").replace(".", ",").replace("_", ".")
        st.info(
            f"**Impacto financiero — Exceso anómalo y sobrecosto:**  \n"
            f"**{exc_fmt} kWh / {_fmt_cop(fin_summary.sobrecosto_anomalias_cop)}**"
        )
        st.metric("Meses sobre tope 173 kWh/apto", f"{fin_summary.months_over_subsistence} / {fin_summary.total_months}")
        st.metric("Pérdida de subsidio sobre exceso", _fmt_cop(fin_summary.perdida_subsidio_cop))
        st.metric("Sobrecosto total por anomalías", _fmt_cop(fin_summary.sobrecosto_anomalias_cop))

    st.divider()
    st.subheader("Tabla de Diagnóstico Prescriptivo Accionable")
    df_anoms = df_view[(df_view["is_anomaly"] == 1) & (df_view["severidad"].isin(selected_severities))].copy()
    if df_anoms.empty:
        st.success("No se detectaron anomalías con los filtros seleccionados.")
    else:
        df_anoms = df_anoms.sort_values(by=["sobrecosto_cop", "z_score"], ascending=[False, False])
        display_cols = {
            "timestamp_iso": "Fecha y Hora (ISO 8601)", "tipo_dia": "Tipo Día", "severidad": "Severidad",
            "kwh": "Real (kWh)", "expected_kwh": "Esperado (kWh)", "exceso_kwh": "Exceso (kWh)",
            "z_score": "Z-Score", "sensacion_termica_c": "Sensación (°C)", "humedad_pct": "Humedad (%)",
            "sobrecosto_cop": "Sobrecosto ($COP)", "causa_probable": "Causa Probable", "accion_recomendada": "Acción Técnica Recomendada",
        }
        table_df = df_anoms[list(display_cols.keys())].rename(columns=display_cols)
        st.dataframe(table_df, use_container_width=True, hide_index=True, height=370, column_config={"Sobrecosto ($COP)": st.column_config.NumberColumn(format="$ %d")})

        exp_c1, exp_c2, _ = st.columns([1, 1, 2])
        with exp_c1:
            st.download_button("📄 Exportar Auditoría (.CSV)", data=table_df.to_csv(index=False).encode("utf-8-sig"), file_name="auditoria_energetica_barranquilla.csv", mime="text/csv", use_container_width=True)
        with exp_c2:
            summary_export = {
                "Formato Ingestado": etl_report.source_format, "Estrato": estrato, "Apartamentos": int(num_units),
                "Tarifa CU (COP/kWh)": float(cu_cop), "Consumo Total Ventana (kWh)": round(view_total_kwh, 2),
                "Promedio Mensual por Apto (kWh)": round(view_monthly_per_unit, 2), "% Umbral Subsistencia (173 kWh)": round(view_pct_subsistence, 1),
                "Anomalías Críticas": n_crit, "Anomalías Moderadas": n_mod, "Anomalías Leves": n_leve,
                "Sobrecosto Total Estimado (COP)": round(view_sobrecosto_cop, 0), "Pérdida Subsidio Anual (COP)": round(fin_summary.perdida_subsidio_cop, 0),
            }
            xlsx_bytes = _build_excel_report(table_df, df_monthly, special_sample_df, summary_export)
            st.download_button("📊 Exportar Reporte Completo (.XLSX)", data=xlsx_bytes, file_name="reporte_auditoria_energetica_baq.xlsx", mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet", use_container_width=True)

with tab4:
    st.subheader("Validación Científica del Modelo No Supervisado (Protocolo 5% Inyectado)")
    t1, t2, t3, t4 = st.columns(4)
    t1.metric("📦 Tamaño Artefacto .joblib", f"{model_meta.model_size_kb:.1f} KB", delta="< 5.120 KB (OK)")
    t2.metric("⏱️ Tiempo de Inferencia", f"{model_meta.inference_time_ms:.0f} ms", delta="Complejidad lineal O(n)")
    t3.metric("🌳 Árboles Isolation Forest", f"{model_meta.n_estimators}", delta=f"Contaminación {model_meta.contamination:.0%}")
    t4.metric("📊 Registros Evaluados", f"{model_meta.n_samples:,}".replace(",", "."), delta="Apto 512 MB RAM")
    st.divider()

    if val_metrics is not None:
        v1, v2, v3, v4, v5 = st.columns(5)
        v1.metric("🔍 Recall (Sensibilidad)", f"{val_metrics.recall * 100:.2f} %")
        v2.metric("🏆 F1-Score", f"{val_metrics.f1_score * 100:.2f} %")
        v3.metric("🎯 Precision", f"{val_metrics.precision * 100:.2f} %")
        v4.metric("🚫 FPR (Falsos Pos.)", f"{val_metrics.fpr * 100:.2f} %")
        v5.metric("📈 ROC-AUC", f"{val_metrics.roc_auc:.4f}")
    else:
        st.info("El archivo cargado no contiene columna `is_injected_anomaly`. Selecciona **Dataset Calibrado con Etiquetas (365 días)** para ver las métricas de desempeño del detector en vivo.")

    fig_det_sev = _render_detector_and_severity_figure(
        val_metrics=val_metrics,
        n_samples=model_meta.n_samples,
        n_leve=n_leve_full,
        n_mod=n_mod_full,
        n_crit=n_crit_full,
    )
    st.plotly_chart(fig_det_sev, use_container_width=True, config=PLOTLY_CONFIG)

    if val_metrics is not None:
        vc1, vc2 = st.columns([1, 1.2])
        with vc1:
            fig_cm = go.Figure(
                data=go.Heatmap(
                    z=[[val_metrics.tn, val_metrics.fp], [val_metrics.fn, val_metrics.tp]],
                    x=["Predicho: Normal", "Predicho: Anomalía"],
                    y=["Real: Normal", "Real: Anomalía"],
                    text=[[f"VN: {val_metrics.tn}", f"FP: {val_metrics.fp}"], [f"FN: {val_metrics.fn}", f"VP: {val_metrics.tp}"]],
                    texttemplate="<b>%{text}</b>",
                    textfont=dict(size=14, color="#0F172A"),
                    colorscale="Blues",
                    showscale=False,
                )
            )
            _apply_publication_style(fig_cm, height=340, show_xgrid=False, show_ygrid=False, margin=dict(l=95, r=20, t=50, b=45))
            fig_cm.update_layout(title=dict(text=f"Matriz de Confusión ({model_meta.n_samples:,} horas)".replace(",", "."), font=dict(color="#0F172A", size=13)))
            st.plotly_chart(fig_cm, use_container_width=True, config=PLOTLY_CONFIG)
        with vc2:
            if val_metrics.by_type_recall:
                type_df = pd.DataFrame([{"Tipo de Anomalía Inyectada": k, "Tasa de Detección (%)": round(v * 100, 1)} for k, v in val_metrics.by_type_recall.items()]).sort_values("Tasa de Detección (%)", ascending=True)
                fig_rec = px.bar(type_df, x="Tasa de Detección (%)", y="Tipo de Anomalía Inyectada", orientation="h", text="Tasa de Detección (%)", color="Tasa de Detección (%)", color_continuous_scale="Tealgrn", range_x=[0, 112], title="Tasa de Detección (Recall) por Escenario")
                fig_rec.update_traces(texttemplate="%{text:.1f}%", textposition="outside", textfont=dict(color="#0F172A"))
                _apply_publication_style(fig_rec, height=340, show_xgrid=True, show_ygrid=False, margin=dict(l=20, r=25, t=50, b=45))
                fig_rec.update_layout(coloraxis_showscale=False, title=dict(font=dict(color="#0F172A", size=13)))
                st.plotly_chart(fig_rec, use_container_width=True, config=PLOTLY_CONFIG)

with tab5:
    st.subheader("Calidad de Datos y Transformación Automatizada")
    q1, q2, q3, q4 = st.columns(4)
    q1.metric("Formato Ingestado", etl_report.source_format)
    q2.metric("Registros Limpios", f"{etl_report.clean_rows:,}".replace(",", "."))
    q3.metric("Duplicados / Vacíos", f"{etl_report.duplicates_removed} / {etl_report.missing_kwh_imputed}")
    q4.metric("Cobertura Temporal", f"{etl_report.coverage_days:.0f} días")
    st.caption(f"Rango ISO 8601 normalizado: `{etl_report.start_iso}` → `{etl_report.end_iso}`")
    st.divider()
    st.subheader("Hoja de Ruta Tecnológica: MVP (Coste $0) vs Producción Comercial")
    arch_df = pd.DataFrame([
        {"Capa": "Frontend", "MVP ($0 COP)": "Streamlit + Plotly interactivo", "Producción Comercial": "Next.js (React + TypeScript) + Tailwind + Apache ECharts"},
        {"Capa": "Backend / ETL", "MVP ($0 COP)": "Python 3.11 modular (XML/CSV/XLSX auto-adaptativo + Clima + Calendario)", "Producción Comercial": "FastAPI + Celery + Redis"},
        {"Capa": "Ingesta", "MVP ($0 COP)": "Batch automatizado XML / CSV / XLSX", "Producción Comercial": "Streaming IoT MQTT (EMQX) + Apache Kafka cada 15 min"},
        {"Capa": "Motor IA", "MVP ($0 COP)": "IsolationForest + Rolling Z-Score térmico (.joblib < 5 MB)", "Producción Comercial": "Isolation Forest + LSTM Autoencoder (PyTorch) + MLflow"},
        {"Capa": "Base de Datos", "MVP ($0 COP)": "Supabase Free Tier (500 MB) / archivos planos", "Producción Comercial": "TimescaleDB + AWS S3"},
        {"Capa": "Despliegue", "MVP ($0 COP)": "GitHub + Streamlit Community Cloud (gratuito)", "Producción Comercial": "Docker + Kubernetes (EKS / Cloud Run) + GitHub Actions"},
    ])
    st.dataframe(arch_df, use_container_width=True, hide_index=True)
