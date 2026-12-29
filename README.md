# ⚡ Plataforma Analítica Web de Auditoría Energética Residencial — Barranquilla

Plataforma web analítica desacoplada (**MVP coste \$0 COP**) para edificios multifamiliares (estratos 3 y 4) en **Barranquilla, Atlántico**.

## Funcionalidades Principales
- **Transformación Automatizada (`.XML`, `.CSV`, `.XLSX`):** Extrae fechas/horas (incluso separadas), convierte `Wh` → `kWh` y normaliza decimales latinoamericanos.
- **Clima Automático IDEAM / Open-Meteo:** Asocia temperatura, humedad relativa, sensación térmica (Heat Index) y estado del tiempo de Barranquilla sin intervención del cliente, más **proyección automática a 7 días**.
- **Calendario de Días Especiales (Colombia):** Identifica festivos oficiales con nombre en español y fines de semana, con calendario mensual visual y tabla de muestra exportable.
- **Motor IA No Supervisada:** Isolation Forest + Rolling Z-Score térmico (`.joblib` < 5 MB) y clasificación en 3 niveles (Leve, Moderada, Crítica) con validación científica en vivo.
- **Motor Tarifario CREG/UPME:** Tope de Consumo de Subsistencia (**173 kWh/mes**), simulación de pérdida de subsidio en Estrato 3 y diagnóstico prescriptivo en `$COP`.

## Ejecución Local
```powershell
.\.venv\Scripts\Activate.ps1
python tests/test_pipeline.py
streamlit run app.py
```
