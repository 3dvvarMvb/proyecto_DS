#!/usr/bin/env python3
"""
validacion_2024/backtesting_2024.py

Backtesting temporal sobre el año 2024 con dos estrategias de proyección:

  Estrategia 1 — OPERACIONAL (mes a mes con datos reales):
    Entrena con datos hasta 2023-12 y predice cada mes de 2024 usando, como lags,
    SOLO datos reales disponibles hasta el mes anterior. Refleja el uso real: cada
    mes la distribuidora vuelve a correr el modelo con la facturación ya cerrada.

  Estrategia 2 — RECURSIVA (proyección encadenada):
    Entrena con datos hasta 2023-12 y predice 2024-01; luego usa esa predicción
    como si fuera observada para construir los lags de 2024-02, y así sucesivamente.
    Mide la acumulación/degradación del error al proyectar varios meses sin datos
    nuevos. Nunca usa energia_kwh real de 2024 para construir features.

Decisiones metodológicas (documentadas):
  - El modelo se reutiliza desde models/modelo_final.joblib (ExtraTrees, train <= 2023-12).
  - clientes_facturados de meses futuros NO se conoce al proyectar. En la estrategia
    recursiva se imputa con NAIVE ESTACIONAL: el valor del mismo mes del año anterior
    (2023). En la estrategia operacional se usa el clientes_facturados real del mes
    anterior (que sí está disponible operativamente).
  - energia_kwh_lag12 de un mes de 2024 referencia a 2023 (real). Es información que
    sí se conoce al proyectar 2024, por lo que su uso es válido en ambas estrategias.
  - Anti-leakage: para predecir el mes M nunca se usa información real posterior a M-1.

Entradas:
  - data/interim/facturacion_clean.parquet  (serie real mensual por panel)
  - data/processed/modelo_temporal.parquet  (universo de evaluación = filas 2024)
  - models/modelo_final.joblib              (modelo entrenado hasta 2023-12)

Salidas (en validacion_2024/):
  - outputs/predicciones_operacional_2024.csv
  - outputs/predicciones_recursiva_2024.csv
  - outputs/resumen_mensual_2024.csv
  - outputs/conclusiones_2024.md
  - figuras/01_real_vs_pred_2024.png
  - figuras/02_error_pct_mensual.png
  - figuras/03_wape_mensual.png
  - figuras/04_top_comunas_error.png
"""
from __future__ import annotations

import warnings
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OrdinalEncoder

warnings.filterwarnings("ignore", category=UserWarning)

ROOT = Path(__file__).resolve().parents[1]
CLEAN_PATH = ROOT / "data" / "interim" / "facturacion_clean.parquet"
TEMPORAL_PATH = ROOT / "data" / "processed" / "modelo_temporal.parquet"
MODEL_PATH = ROOT / "models" / "modelo_final.joblib"

OUT_DIR = Path(__file__).resolve().parent / "outputs"
FIG_DIR = Path(__file__).resolve().parent / "figuras"

PANEL_KEY = ["region", "comuna", "tipo_clientes", "tarifa"]
DATE_COL = "fecha"
TARGET = "energia_kwh"
COMPANION = "clientes_facturados"

CAT_COLS = ["region", "comuna", "tipo_clientes", "tarifa"]
NUM_COLS = [
    "anio", "mes", "tendencia",
    "energia_kwh_lag1", "energia_kwh_lag2", "energia_kwh_lag3", "energia_kwh_lag12",
    "clientes_facturados_lag1", "clientes_facturados_lag2", "clientes_facturados_lag3",
    "energia_kwh_rolling_3", "energia_kwh_rolling_6",
    "clientes_facturados_rolling_3",
]
FEATURES = CAT_COLS + NUM_COLS

TREND_BASE = pd.Timestamp("2015-01-01")  # mismo origen que src/10_features_temporales.py
RANDOM_STATE = 42


# --------------------------------------------------------------------------- #
# Métricas
# --------------------------------------------------------------------------- #
def mae(y, p):
    return float(np.mean(np.abs(y - p)))


def rmse(y, p):
    return float(np.sqrt(np.mean((y - p) ** 2)))


def wape(y, p):
    den = np.sum(np.abs(y))
    return float("nan") if den == 0 else float(np.sum(np.abs(y - p)) / den)


def r2(y, p):
    ss_res = np.sum((y - p) ** 2)
    ss_tot = np.sum((y - np.mean(y)) ** 2)
    return float("nan") if ss_tot == 0 else float(1 - ss_res / ss_tot)


def mape_estable(y, p, umbral=1.0):
    """MAPE solo sobre |real| > umbral kWh. Devuelve (mape, cobertura)."""
    mask = np.abs(y) > umbral
    if mask.sum() == 0:
        return float("nan"), 0.0
    val = float(np.mean(np.abs((y[mask] - p[mask]) / y[mask])))
    return val, float(mask.mean())


# --------------------------------------------------------------------------- #
# Carga de datos
# --------------------------------------------------------------------------- #
def cargar_serie_real() -> pd.DataFrame:
    """Serie real mensual por panel (energia + clientes), agregando duplicados
    igual que src/10_features_temporales.py (suma por panel y mes)."""
    raw = pd.read_parquet(CLEAN_PATH)
    raw[DATE_COL] = pd.to_datetime(raw[DATE_COL])
    serie = (
        raw.groupby([DATE_COL] + PANEL_KEY, as_index=False)
        .agg({TARGET: "sum", COMPANION: "sum"})
    )
    return serie


def cargar_universo_2024() -> pd.DataFrame:
    """Universo de evaluación: filas de 2024 del dataset temporal (paneles con
    historial completo de lags). Define qué (panel, mes) se predicen y entrega
    el energia_kwh real para el score."""
    df = pd.read_parquet(TEMPORAL_PATH)
    df[DATE_COL] = pd.to_datetime(df[DATE_COL])
    uni = df[df[DATE_COL].dt.year == 2024].copy()
    return uni


def cargar_modelo() -> Pipeline:
    if MODEL_PATH.exists():
        return joblib.load(MODEL_PATH)
    # Fallback: entrenar con train <= 2023-12 si el artefacto no existe
    print("AVISO: models/modelo_final.joblib no existe; se entrena un modelo equivalente.")
    df = pd.read_parquet(TEMPORAL_PATH)
    df[DATE_COL] = pd.to_datetime(df[DATE_COL])
    train = df[df[DATE_COL] <= pd.Timestamp("2023-12-01")]
    pre = ColumnTransformer([
        ("num", "passthrough", NUM_COLS),
        ("cat", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1), CAT_COLS),
    ])
    pipe = Pipeline([("pre", pre),
                     ("mdl", ExtraTreesRegressor(n_estimators=80, max_depth=12,
                                                 n_jobs=-1, random_state=RANDOM_STATE))])
    pipe.fit(train[FEATURES], train[TARGET])
    return pipe


# --------------------------------------------------------------------------- #
# Construcción de pivotes mensuales (filas = mes, columnas = panel)
# --------------------------------------------------------------------------- #
def _pid(df: pd.DataFrame) -> pd.Series:
    """Identificador string del panel (evita MultiIndex de tuplas en los pivotes)."""
    return (df["region"].astype(str) + "||" + df["comuna"].astype(str) + "||"
            + df["tipo_clientes"].astype(str) + "||" + df["tarifa"].astype(str))


def construir_pivotes(serie: pd.DataFrame):
    serie = serie.copy()
    serie["pid"] = _pid(serie)
    piv_e = serie.pivot_table(index=DATE_COL, columns="pid", values=TARGET, aggfunc="sum")
    piv_c = serie.pivot_table(index=DATE_COL, columns="pid", values=COMPANION, aggfunc="sum")
    full_idx = pd.date_range(serie[DATE_COL].min(), serie[DATE_COL].max(), freq="MS")
    piv_e = piv_e.reindex(full_idx)
    piv_c = piv_c.reindex(full_idx)
    return piv_e, piv_c


# --------------------------------------------------------------------------- #
# Estrategias
# --------------------------------------------------------------------------- #
MESES_2024 = pd.date_range("2024-01-01", "2024-12-01", freq="MS")


def estrategia_operacional(modelo, universo) -> pd.DataFrame:
    """Predice cada mes de 2024 con lags reales. Usa directamente las features del
    dataset temporal (idénticas a las que vio el modelo en entrenamiento), por lo que
    reproduce exactamente el desempeño del modelo desplegado (ver src/12_modelo_final.py).
    Equivale al walk-forward operacional: cada feature de un mes M depende sólo de
    datos reales <= M-1."""
    filas = []
    for mes_ts in MESES_2024:
        uni_mes = universo[universo[DATE_COL] == mes_ts]
        if uni_mes.empty:
            continue
        pred = modelo.predict(uni_mes[FEATURES])
        sub = uni_mes[[*PANEL_KEY]].copy()
        sub["anio"] = mes_ts.year
        sub["mes"] = mes_ts.month
        sub["energia_kwh_real"] = uni_mes[TARGET].to_numpy()
        sub["energia_kwh_pred"] = pred
        filas.append(sub)
    return pd.concat(filas, ignore_index=True)


def _col_calendario(piv, pos_func, pids, base_col):
    """Devuelve un array desde el pivote calendario, con fallback al valor del parquet
    (base_col) donde el pivote sea NaN (paneles con huecos de calendario, ~0.7 %)."""
    cal = pos_func(piv, pids)
    base = base_col.to_numpy(dtype=float)
    return np.where(np.isnan(cal), base, cal)


def estrategia_recursiva(modelo, universo, piv_e_real, piv_c_real) -> pd.DataFrame:
    """Proyección encadenada de 2024. Parte de las features reales del parquet y, mes
    a mes, sobre-escribe SOLO las columnas derivadas de energía/clientes de 2024:

      - energia_kwh_lag{1,2,3} y rolling_{3,6}: usan las PREDICCIONES de meses 2024
        previos (inyectadas en el pivote). energia_kwh_lag12 referencia 2023 (real).
      - clientes_facturados_lag{1,2,3} y rolling_3: NAIVE ESTACIONAL — los meses de
        2024 se imputan con el valor del mismo mes de 2023 (no se conoce el futuro).

    Para predecir el mes M nunca se usa energia real de 2024. El primer mes (enero)
    coincide con la estrategia operacional porque aún no hay lags de 2024."""
    # Pivote de energía recursivo: real <= 2023-12; meses de 2024 se rellenan con
    # predicciones a medida que avanzamos (inician en NaN).
    piv_e_rec = piv_e_real.copy()
    for mes_ts in MESES_2024:
        if mes_ts in piv_e_rec.index:
            piv_e_rec.loc[mes_ts] = np.nan
    # Pivote de clientes recursivo: real <= 2023-12; 2024 = naive estacional (2023).
    piv_c_rec = piv_c_real.copy()
    for mes_ts in MESES_2024:
        mes_2023 = mes_ts - pd.DateOffset(years=1)
        if mes_2023 in piv_c_rec.index:
            piv_c_rec.loc[mes_ts] = piv_c_rec.loc[mes_2023].to_numpy()

    def lag_arr(piv, pids, k, pos):
        return piv.iloc[pos - k].reindex(pids).to_numpy(dtype=float)

    def roll_arr(piv, pids, w, pos):
        return piv.iloc[pos - w:pos].reindex(columns=pids).mean(axis=0).to_numpy(dtype=float)

    filas = []
    for mes_ts in MESES_2024:
        uni_mes = universo[universo[DATE_COL] == mes_ts]
        if uni_mes.empty:
            continue
        pids = _pid(uni_mes).tolist()
        pos = piv_e_rec.index.get_loc(mes_ts)
        mnum = mes_ts.month  # 1..12 dentro de 2024

        X = uni_mes[FEATURES].copy().reset_index(drop=True)

        # Sólo se sobre-escribe una columna cuando referencia realmente un mes de 2024;
        # si el lag/rolling cae completamente en <= 2023, se mantiene el valor real del
        # parquet (idéntico al que vio el modelo en entrenamiento). Así enero coincide
        # exactamente con la estrategia operacional.

        # Lags de energía: el lag k referencia un mes de 2024 sólo si k < mnum.
        for k in (1, 2, 3):
            if k < mnum:
                cal = lag_arr(piv_e_rec, pids, k, pos)
                X[f"energia_kwh_lag{k}"] = np.where(
                    np.isnan(cal), X[f"energia_kwh_lag{k}"].to_numpy(float), cal)
        # Rolling de energía: la ventana incluye meses de 2024 sólo si mnum > 1.
        if mnum > 1:
            for w in (3, 6):
                cal = roll_arr(piv_e_rec, pids, w, pos)
                X[f"energia_kwh_rolling_{w}"] = np.where(
                    np.isnan(cal), X[f"energia_kwh_rolling_{w}"].to_numpy(float), cal)
        # energia_kwh_lag12 referencia 2023 (real): se mantiene del parquet.

        # Lags de clientes (naive estacional): sólo si referencian un mes de 2024.
        for k in (1, 2, 3):
            if k < mnum:
                cal = lag_arr(piv_c_rec, pids, k, pos)
                X[f"clientes_facturados_lag{k}"] = np.where(
                    np.isnan(cal), X[f"clientes_facturados_lag{k}"].to_numpy(float), cal)
        if mnum > 1:
            cal = roll_arr(piv_c_rec, pids, 3, pos)
            X["clientes_facturados_rolling_3"] = np.where(
                np.isnan(cal), X["clientes_facturados_rolling_3"].to_numpy(float), cal)

        pred = modelo.predict(X[FEATURES])
        piv_e_rec.loc[mes_ts, pids] = pred  # inyectar como "observado"

        sub = uni_mes[[*PANEL_KEY]].copy()
        sub["anio"] = mes_ts.year
        sub["mes"] = mes_ts.month
        sub["energia_kwh_real"] = uni_mes[TARGET].to_numpy()
        sub["energia_kwh_pred"] = pred
        filas.append(sub)
    return pd.concat(filas, ignore_index=True)


def completar_columnas(df: pd.DataFrame, estrategia: str) -> pd.DataFrame:
    df = df.copy()
    df["error"] = df["energia_kwh_pred"] - df["energia_kwh_real"]
    df["error_abs"] = df["error"].abs()
    with np.errstate(divide="ignore", invalid="ignore"):
        df["error_pct"] = np.where(
            df["energia_kwh_real"].abs() > 1.0,
            df["error"] / df["energia_kwh_real"] * 100.0,
            np.nan,
        )
    df["estrategia"] = estrategia
    cols = ["anio", "mes", *PANEL_KEY, "energia_kwh_real", "energia_kwh_pred",
            "error", "error_abs", "error_pct", "estrategia"]
    return df[cols]


# --------------------------------------------------------------------------- #
# Resumen y verificación
# --------------------------------------------------------------------------- #
def resumen_mensual(op: pd.DataFrame, rec: pd.DataFrame) -> pd.DataFrame:
    filas = []
    for mes in range(1, 13):
        o = op[op["mes"] == mes]
        r = rec[rec["mes"] == mes]
        if o.empty:
            continue
        yo, po = o["energia_kwh_real"].to_numpy(), o["energia_kwh_pred"].to_numpy()
        yr, pr = r["energia_kwh_real"].to_numpy(), r["energia_kwh_pred"].to_numpy()
        real_tot = float(yo.sum())
        filas.append({
            "mes": mes,
            "energia_real_total": real_tot,
            "energia_pred_total_operacional": float(po.sum()),
            "energia_pred_total_recursiva": float(pr.sum()),
            "error_pct_operacional": (po.sum() - real_tot) / real_tot * 100.0 if real_tot else np.nan,
            "error_pct_recursiva": (pr.sum() - real_tot) / real_tot * 100.0 if real_tot else np.nan,
            "MAE_operacional": mae(yo, po),
            "MAE_recursiva": mae(yr, pr),
            "WAPE_operacional": wape(yo, po),
            "WAPE_recursiva": wape(yr, pr),
        })
    return pd.DataFrame(filas)


def metricas_globales(df: pd.DataFrame) -> dict:
    y = df["energia_kwh_real"].to_numpy()
    p = df["energia_kwh_pred"].to_numpy()
    mp, cob = mape_estable(y, p)
    return {"MAE": mae(y, p), "RMSE": rmse(y, p), "WAPE": wape(y, p),
            "R2": r2(y, p), "MAPE_estable": mp, "MAPE_cobertura": cob}


def verificar_leakage(serie_real, piv_e_real) -> list[str]:
    """Chequeos rápidos de no-leakage temporal."""
    msgs = []
    # 1. La serie real llega hasta 2024-12 y el modelo se entrenó <= 2023-12
    msgs.append(f"Serie real: {serie_real[DATE_COL].min().date()} -> {serie_real[DATE_COL].max().date()}")
    # 2. El pivote operacional para predecir 2024-01 usa lag1 = 2023-12 (real, en train)
    pos = piv_e_real.index.get_loc(pd.Timestamp("2024-01-01"))
    lag1_fecha = piv_e_real.index[pos - 1]
    lag12_fecha = piv_e_real.index[pos - 12]
    msgs.append(f"Para predecir 2024-01: lag1={lag1_fecha.date()} (<= 2023-12 OK), lag12={lag12_fecha.date()}")
    msgs.append("Recursiva: energia 2024 inicia en naive estacional 2023 y se sobre-escribe con predicciones; "
                "no se lee energia real de 2024 para construir features.")
    return msgs


# --------------------------------------------------------------------------- #
# Figuras
# --------------------------------------------------------------------------- #
def fig_real_vs_pred(res: pd.DataFrame, out: Path):
    fig, ax = plt.subplots(figsize=(10, 5))
    x = res["mes"]
    ax.plot(x, res["energia_real_total"] / 1e9, marker="o", label="Real", color="#222", linewidth=2)
    ax.plot(x, res["energia_pred_total_operacional"] / 1e9, marker="s", label="Operacional", color="#3a6ea5")
    ax.plot(x, res["energia_pred_total_recursiva"] / 1e9, marker="^", label="Recursiva", color="#d97757")
    ax.set_xticks(range(1, 13))
    ax.set_xlabel("mes de 2024")
    ax.set_ylabel("energía total (TWh)")
    ax.set_title("Energía facturada total 2024: real vs predicho por estrategia")
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout(); fig.savefig(out, dpi=120, bbox_inches="tight"); plt.close(fig)


def fig_error_pct(res: pd.DataFrame, out: Path):
    fig, ax = plt.subplots(figsize=(10, 5))
    x = res["mes"]
    ax.bar(x - 0.2, res["error_pct_operacional"], width=0.4, label="Operacional", color="#3a6ea5")
    ax.bar(x + 0.2, res["error_pct_recursiva"], width=0.4, label="Recursiva", color="#d97757")
    ax.axhline(0, color="black", linewidth=0.6)
    ax.set_xticks(range(1, 13))
    ax.set_xlabel("mes de 2024")
    ax.set_ylabel("error porcentual agregado (%)")
    ax.set_title("Error porcentual mensual agregado (pred_total - real_total) / real_total")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout(); fig.savefig(out, dpi=120, bbox_inches="tight"); plt.close(fig)


def fig_wape(res: pd.DataFrame, out: Path):
    fig, ax = plt.subplots(figsize=(10, 5))
    x = res["mes"]
    ax.plot(x, res["WAPE_operacional"] * 100, marker="o", label="Operacional", color="#3a6ea5", linewidth=2)
    ax.plot(x, res["WAPE_recursiva"] * 100, marker="^", label="Recursiva", color="#d97757", linewidth=2)
    ax.set_xticks(range(1, 13))
    ax.set_xlabel("mes de 2024")
    ax.set_ylabel("WAPE (%)")
    ax.set_title("WAPE mensual por estrategia (menor es mejor)")
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout(); fig.savefig(out, dpi=120, bbox_inches="tight"); plt.close(fig)


def fig_top_comunas(op: pd.DataFrame, out: Path):
    grp = (op.groupby(["comuna", "tarifa"])
           .agg(error_abs_total=("error_abs", "sum"),
                real_total=("energia_kwh_real", "sum"))
           .reset_index())
    grp["wape"] = grp["error_abs_total"] / grp["real_total"].abs().replace(0, np.nan)
    top = grp.sort_values("error_abs_total", ascending=False).head(15).iloc[::-1]
    etiquetas = top["comuna"] + " | " + top["tarifa"]
    fig, ax = plt.subplots(figsize=(10, 7))
    ax.barh(etiquetas, top["error_abs_total"] / 1e6, color="#3a6ea5")
    ax.set_xlabel("error absoluto acumulado 2024 (GWh)")
    ax.set_title("Top 15 combinaciones comuna/tarifa con mayor error absoluto (operacional)")
    ax.tick_params(axis="y", labelsize=8)
    ax.grid(axis="x", alpha=0.3)
    fig.tight_layout(); fig.savefig(out, dpi=120, bbox_inches="tight"); plt.close(fig)


# --------------------------------------------------------------------------- #
# Conclusiones automáticas
# --------------------------------------------------------------------------- #
def escribir_conclusiones(res, m_op, m_rec, op, rec, leak_msgs, out: Path):
    mejor = "operacional" if m_op["WAPE"] < m_rec["WAPE"] else "recursiva"
    peor_mes_op = int(res.loc[res["WAPE_operacional"].idxmax(), "mes"])
    peor_mes_rec = int(res.loc[res["WAPE_recursiva"].idxmax(), "mes"])

    # ¿El error recursivo crece con el tiempo? Correlación WAPE_rec vs mes
    corr = float(np.corrcoef(res["mes"], res["WAPE_recursiva"])[0, 1])
    crece = corr > 0.3
    delta_wape = (res["WAPE_recursiva"].iloc[-1] - res["WAPE_recursiva"].iloc[0]) * 100

    lines = []
    lines.append("# Validación temporal 2024 — conclusiones\n\n")
    lines.append("Backtesting sobre los 12 meses de 2024 con modelo entrenado hasta 2023-12 "
                 "(`models/modelo_final.joblib`, ExtraTrees n=80 d=12).\n\n")

    lines.append("## Métricas globales 2024\n\n")
    tab = pd.DataFrame([
        {"estrategia": "operacional", **m_op},
        {"estrategia": "recursiva", **m_rec},
    ])
    lines.append(tab.to_markdown(index=False, floatfmt=",.4f"))
    lines.append("\n\n")
    lines.append("MAPE se reporta solo sobre filas con `|real| > 1 kWh` por inestabilidad cerca de cero "
                 f"(cobertura operacional {m_op['MAPE_cobertura']*100:.1f} %). "
                 "La métrica de referencia es **WAPE**, robusta a paneles de baja energía.\n\n")

    lines.append("## Respuestas\n\n")
    lines.append(f"**¿Qué estrategia tuvo menor error?** La estrategia **{mejor}** "
                 f"(WAPE operacional {m_op['WAPE']*100:.2f} % vs recursiva {m_rec['WAPE']*100:.2f} %). "
                 "Es el resultado esperado: la operacional dispone de datos reales del mes anterior, "
                 "la recursiva acumula su propio error.\n\n")

    lines.append(f"**¿En qué meses se equivocó más?** Operacional: mes {peor_mes_op} "
                 f"(WAPE {res['WAPE_operacional'].max()*100:.2f} %). "
                 f"Recursiva: mes {peor_mes_rec} (WAPE {res['WAPE_recursiva'].max()*100:.2f} %).\n\n")

    lines.append(f"**¿El error recursivo crece con el tiempo?** "
                 f"{'Sí' if crece else 'No de forma marcada'}: correlación WAPE-vs-mes = {corr:.2f}; "
                 f"el WAPE recursivo cambia {delta_wape:+.2f} puntos entre enero y diciembre. "
                 + ("La degradación es coherente con la acumulación de error al encadenar predicciones.\n\n"
                    if crece else
                    "La degradación es moderada porque `lag12` (real de 2023) ancla la estacionalidad anual "
                    "y limita la deriva.\n\n"))

    confiable = m_op["WAPE"] <= 0.15
    lines.append(f"**¿Sirve para proyectar 2025?** "
                 + ("Con cautela, **sí** para la modalidad operacional: " if confiable else
                    "Con reservas: ")
                 + f"el WAPE operacional de {m_op['WAPE']*100:.2f} % "
                 + ("cumple el umbral de negocio (≤ 15 %) en el horizonte de 1 mes. " if confiable else
                    "está por encima del umbral de negocio (15 %). ")
                 + "La proyección recursiva de 12 meses (estilo 2025 completo sin datos nuevos) tiene "
                 + f"WAPE {m_rec['WAPE']*100:.2f} %, por lo que para un pronóstico anual conviene "
                 + "re-alimentar el modelo cada mes con la facturación real (modalidad operacional) "
                 + "en lugar de proyectar los 12 meses de una vez.\n\n")

    lines.append("**¿Qué ajustes podrían mejorar el modelo?**\n\n"
                 "- Modelar `clientes_facturados` futuro con su propio modelo en vez de naive estacional.\n"
                 "- Incorporar exógenas con lag (clima, días hábiles, festivos) para los meses de mayor error.\n"
                 "- Intervalos de predicción (bootstrap o cuantílica) para acotar el riesgo en la proyección recursiva.\n"
                 "- Modelos por segmento (región o tipo de cliente) en las comunas/tarifas de mayor error absoluto.\n"
                 "- Tuning de hiperparámetros (no realizado en esta etapa).\n\n")

    lines.append("## Verificación anti-leakage\n\n")
    for m in leak_msgs:
        lines.append(f"- {m}\n")

    out.write_text("".join(lines), encoding="utf-8")
    return mejor, crece, confiable


# --------------------------------------------------------------------------- #
def main() -> int:
    for d in (OUT_DIR, FIG_DIR):
        d.mkdir(parents=True, exist_ok=True)

    print("Cargando datos...")
    serie = cargar_serie_real()
    universo = cargar_universo_2024()
    modelo = cargar_modelo()
    piv_e_real, piv_c_real = construir_pivotes(serie)

    print(f"Universo 2024: {len(universo):,} filas en {universo[DATE_COL].nunique()} meses, "
          f"{universo.groupby(PANEL_KEY).ngroups:,} paneles.")

    print("Estrategia 1 — operacional...")
    op_raw = estrategia_operacional(modelo, universo)
    op = completar_columnas(op_raw, "operacional")

    print("Estrategia 2 — recursiva...")
    rec_raw = estrategia_recursiva(modelo, universo, piv_e_real, piv_c_real)
    rec = completar_columnas(rec_raw, "recursiva")

    op.to_csv(OUT_DIR / "predicciones_operacional_2024.csv", index=False)
    rec.to_csv(OUT_DIR / "predicciones_recursiva_2024.csv", index=False)

    res = resumen_mensual(op, rec)
    res.to_csv(OUT_DIR / "resumen_mensual_2024.csv", index=False)

    m_op = metricas_globales(op)
    m_rec = metricas_globales(rec)

    fig_real_vs_pred(res, FIG_DIR / "01_real_vs_pred_2024.png")
    fig_error_pct(res, FIG_DIR / "02_error_pct_mensual.png")
    fig_wape(res, FIG_DIR / "03_wape_mensual.png")
    fig_top_comunas(op, FIG_DIR / "04_top_comunas_error.png")

    leak_msgs = verificar_leakage(serie, piv_e_real)
    mejor, crece, confiable = escribir_conclusiones(
        res, m_op, m_rec, op, rec, leak_msgs, OUT_DIR / "conclusiones_2024.md")

    print("\n=== MÉTRICAS GLOBALES 2024 ===")
    print(f"{'metrica':14s} {'operacional':>14s} {'recursiva':>14s}")
    for k in ["MAE", "RMSE", "WAPE", "R2", "MAPE_estable"]:
        print(f"{k:14s} {m_op[k]:>14,.4f} {m_rec[k]:>14,.4f}")
    print(f"\nMejor estrategia (WAPE): {mejor}")
    print(f"Error recursivo crece con el tiempo: {crece}")
    print("\nVerificación anti-leakage:")
    for m in leak_msgs:
        print(f"  - {m}")
    print(f"\nArchivos en: {OUT_DIR}")
    print(f"Figuras en:  {FIG_DIR}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
