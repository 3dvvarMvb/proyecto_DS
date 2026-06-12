#!/usr/bin/env python3
"""
src/10_features_temporales.py
Construye un dataset panel mensual con features rezagadas (lag 1, 2, 3, 12) y medias
móviles, para entrenar modelos sin leakage (sin información del mes t).

Entrada:  data/interim/facturacion_clean.parquet
Salida:   data/processed/modelo_temporal.parquet
          reports/fase2_features_temporales.md
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
IN_PATH = ROOT / "data" / "interim" / "facturacion_clean.parquet"
OUT_DIR = ROOT / "data" / "processed"
OUT_PATH = OUT_DIR / "modelo_temporal.parquet"
REPORT = ROOT / "reports" / "fase2_features_temporales.md"

PANEL_KEY = ["region", "comuna", "tipo_clientes", "tarifa"]
DATE_COL = "fecha"
TARGET = "energia_kwh"
COMPANION = "clientes_facturados"


def fmt_int(n: int) -> str:
    return f"{n:,}".replace(",", " ")


def aggregate_panel_duplicates(df: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    """Agrupa por (fecha + panel key) sumando energy y promediando clientes.

    Hay 4990 grupos panel con filas múltiples (5275 filas adicionales). Sin acceso
    a la dimensión faltante en la fuente original, agregamos: la energía se suma
    (la unidad faltante reparte el total entre subfilas) y los clientes se suman
    (mismo criterio). Esto preserva el total de kWh por panel y mes.
    """
    n_in = len(df)
    grouped = (
        df.groupby([DATE_COL] + PANEL_KEY, as_index=False)
        .agg({TARGET: "sum", COMPANION: "sum"})
    )
    n_out = len(grouped)
    return grouped, n_in - n_out


def build_panel_lags(df: pd.DataFrame, lags: tuple[int, ...]) -> pd.DataFrame:
    """Añade columnas lag_k para target y companion sobre cada panel ordenado en el tiempo."""
    df = df.sort_values(PANEL_KEY + [DATE_COL]).reset_index(drop=True)
    g = df.groupby(PANEL_KEY, sort=False)
    for k in lags:
        df[f"{TARGET}_lag{k}"] = g[TARGET].shift(k)
        df[f"{COMPANION}_lag{k}"] = g[COMPANION].shift(k)
    return df


def build_rolling(df: pd.DataFrame, windows: tuple[int, ...]) -> pd.DataFrame:
    """Calcula rolling means SOBRE LA SERIE REZAGADA (no incluye el mes t).

    La operación es: shift(1) -> rolling(w).mean(). Esto garantiza que la media
    móvil de tamaño w para el mes t use sólo los meses t-1 ... t-w.
    """
    df = df.sort_values(PANEL_KEY + [DATE_COL]).reset_index(drop=True)
    for w in windows:
        df[f"{TARGET}_rolling_{w}"] = (
            df.groupby(PANEL_KEY, sort=False)[TARGET]
              .transform(lambda s: s.shift(1).rolling(window=w, min_periods=w).mean())
        )
        df[f"{COMPANION}_rolling_{w}"] = (
            df.groupby(PANEL_KEY, sort=False)[COMPANION]
              .transform(lambda s: s.shift(1).rolling(window=w, min_periods=w).mean())
        )
    return df


def add_calendar_and_trend(df: pd.DataFrame) -> pd.DataFrame:
    df["anio"] = df[DATE_COL].dt.year.astype(int)
    df["mes"] = df[DATE_COL].dt.month.astype(int)
    first = df[DATE_COL].min()
    df["tendencia"] = (
        (df[DATE_COL].dt.year - first.year) * 12 + (df[DATE_COL].dt.month - first.month)
    ).astype(int)
    return df


def main() -> int:
    if not IN_PATH.exists():
        print(f"ERROR: no existe {IN_PATH}. Ejecutar primero src/02_limpieza_facturacion.py")
        return 1

    OUT_DIR.mkdir(parents=True, exist_ok=True)

    raw = pd.read_parquet(IN_PATH)
    raw[DATE_COL] = pd.to_datetime(raw[DATE_COL])
    n_raw = len(raw)
    n_paneles = raw.groupby(PANEL_KEY).ngroups
    rango = (raw[DATE_COL].min(), raw[DATE_COL].max())

    df, dropped_dup = aggregate_panel_duplicates(raw)
    n_after_agg = len(df)

    lags = (1, 2, 3, 12)
    windows = (3, 6)
    df = build_panel_lags(df, lags)
    df = build_rolling(df, windows)
    df = add_calendar_and_trend(df)

    required_lag_cols = [f"{TARGET}_lag{k}" for k in lags] + [
        f"{COMPANION}_lag{k}" for k in (1, 2, 3)
    ]
    required_roll_cols = [f"{TARGET}_rolling_{w}" for w in windows] + [
        f"{COMPANION}_rolling_3"
    ]
    required = required_lag_cols + required_roll_cols

    n_pre_drop = len(df)
    df_clean = df.dropna(subset=required).reset_index(drop=True)
    n_post_drop = len(df_clean)
    rango_clean = (df_clean[DATE_COL].min(), df_clean[DATE_COL].max())

    feature_cols = [
        "anio", "mes", "tendencia",
        "region", "comuna", "tipo_clientes", "tarifa",
        f"{TARGET}_lag1", f"{TARGET}_lag2", f"{TARGET}_lag3", f"{TARGET}_lag12",
        f"{COMPANION}_lag1", f"{COMPANION}_lag2", f"{COMPANION}_lag3",
        f"{TARGET}_rolling_3", f"{TARGET}_rolling_6",
        f"{COMPANION}_rolling_3",
    ]
    final_cols = [DATE_COL] + feature_cols + [TARGET]
    df_final = df_clean[final_cols].copy()
    df_final.to_parquet(OUT_PATH, index=False)

    lines: list[str] = []
    lines.append("# Fase 2 — Construcción de features temporales sin leakage\n\n")
    lines.append("## 1. Origen\n\n")
    lines.append(f"- Archivo de entrada: `{IN_PATH.relative_to(ROOT)}`\n")
    lines.append(f"- Filas originales: **{fmt_int(n_raw)}**\n")
    lines.append(f"- Rango temporal: {rango[0].date()} → {rango[1].date()} ({raw[DATE_COL].nunique()} meses)\n")
    lines.append(f"- Paneles únicos `(region, comuna, tipo_clientes, tarifa)`: **{fmt_int(n_paneles)}**\n")
    lines.append("\n## 2. Agregación de duplicados\n\n")
    lines.append(
        f"- Filas tras agregar por `(fecha + panel key)`: **{fmt_int(n_after_agg)}**.\n"
        f"- Filas eliminadas por duplicidad: **{fmt_int(dropped_dup)}**.\n\n"
        "La fuente original tiene una dimensión adicional no identificable (la clave panel no es única en 4 990 grupos).\n"
        "Se decide **sumar `energia_kwh` y `clientes_facturados` por grupo** para conservar el total mensual por panel.\n"
        "Esta agregación se realiza una sola vez, al inicio del pipeline, y queda registrada en este reporte.\n"
    )
    lines.append("\n## 3. Features creadas\n\n")
    lines.append("| Columna | Descripción |\n|---|---|\n")
    lines.append("| `anio`, `mes` | Calendario directo. |\n")
    lines.append("| `tendencia` | Meses desde el primer mes observado. |\n")
    lines.append("| `region`, `comuna`, `tipo_clientes`, `tarifa` | Variables panel categóricas. |\n")
    lines.append("| `energia_kwh_lag{1,2,3,12}` | Energía facturada en t-1, t-2, t-3 y t-12 (mismo mes año anterior). |\n")
    lines.append("| `clientes_facturados_lag{1,2,3}` | Clientes facturados con rezago de 1, 2 y 3 meses. |\n")
    lines.append("| `energia_kwh_rolling_{3,6}` | Media móvil de energía sobre **meses anteriores** (no incluye t). |\n")
    lines.append("| `clientes_facturados_rolling_3` | Media móvil de clientes sobre los 3 meses previos. |\n")
    lines.append("\n## 4. Eliminación de filas sin historial suficiente\n\n")
    lines.append(
        f"- Filas antes de filtrar nulos por lag/rolling: **{fmt_int(n_pre_drop)}**.\n"
        f"- Filas finales con historial completo: **{fmt_int(n_post_drop)}**.\n"
        f"- Filas descartadas: **{fmt_int(n_pre_drop - n_post_drop)}** "
        f"({(n_pre_drop - n_post_drop) / n_pre_drop * 100:.1f} %).\n"
        f"- Rango temporal usable tras el descarte: **{rango_clean[0].date()} → {rango_clean[1].date()}**.\n\n"
        "Los primeros 12 meses de cada panel quedan fuera por falta de `energia_kwh_lag12`. "
        "Es un costo aceptable: el dataset cubre 10 años, por lo que se conservan ~9 años efectivos de modelado por panel.\n"
    )
    lines.append("\n## 5. Decisión metodológica: sin información de mes t\n\n")
    lines.append(
        "En Presentación 1 el modelo usaba `clientes_facturados` del **mismo mes t** como feature. "
        "Esto producía un R² aparente de 0.97 apoyado en una relación casi contable entre energía y clientes.\n\n"
        "Para Fase 2 el equipo decide eliminar toda variable contemporánea con el target:\n"
        "- `clientes_facturados` del mes t **no se usa**.\n"
        "- Sólo se permiten sus lags (1, 2, 3) y su media móvil de meses previos.\n"
        "- Variables auxiliares SEN (demanda nacional, generación por fuente) **no se incluyen sin rezago**.\n\n"
        "Esto reduce el R² esperado, pero deja un modelo que la distribuidora puede usar el día 1 del mes t.\n"
    )
    lines.append("\n## 6. Conexión con el feedback del profesor\n\n")
    lines.append(
        "- El feedback pidió corregir el leakage con lag 1 o lag 2. Aquí se incluyen lag 1, 2, 3 y 12 (estacionalidad anual).\n"
        "- El feedback pidió que `clientes_facturados` no se siga usando contemporáneamente. Se excluye y se sustituye por sus rezagos.\n"
        "- El feedback pidió validación temporal robusta. Esta etapa entrega el dataset listo para validación expanding-window en el siguiente script.\n"
    )
    lines.append(f"\n## 7. Salida\n\n- Parquet: `{OUT_PATH.relative_to(ROOT)}`\n")
    lines.append(f"- Filas: **{fmt_int(n_post_drop)}** × **{len(final_cols)}** columnas.\n")
    lines.append(f"- Columnas: `{', '.join(final_cols)}`.\n")

    REPORT.write_text("".join(lines), encoding="utf-8")

    print(f"OK. Parquet: {OUT_PATH}")
    print(f"  Filas finales: {fmt_int(n_post_drop)}  Columnas: {len(final_cols)}")
    print(f"  Reporte: {REPORT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
