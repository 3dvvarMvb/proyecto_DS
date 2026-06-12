#!/usr/bin/env python3
"""
src/12_modelo_final.py
Entrena el modelo final seleccionado tras la validación temporal y produce sus
métricas, gráficos y artefacto serializado.

Selección: ExtraTrees(n=80, d=12), elegido por menor WAPE promedio en la
validación expanding-window (ver `reports/fase2_validacion_modelos.md`).

Entrada: data/processed/modelo_temporal.parquet
Salidas:
  - models/modelo_final.joblib
  - reports/fase2_modelo_final.md
  - reports/Imagenes/fase2_04_real_vs_predicho.png
  - reports/Imagenes/fase2_05_residuos.png
  - reports/Imagenes/fase2_06_importancia_variables.png
"""
from __future__ import annotations

import json
import warnings
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OrdinalEncoder

warnings.filterwarnings("ignore", category=UserWarning)

ROOT = Path(__file__).resolve().parents[1]
IN_PATH = ROOT / "data" / "processed" / "modelo_temporal.parquet"
MODELS_DIR = ROOT / "models"
FIG_DIR = ROOT / "reports" / "Imagenes"
REPORT = ROOT / "reports" / "fase2_modelo_final.md"

RANDOM_STATE = 42

CAT_COLS = ["region", "comuna", "tipo_clientes", "tarifa"]
NUM_COLS = [
    "anio", "mes", "tendencia",
    "energia_kwh_lag1", "energia_kwh_lag2", "energia_kwh_lag3", "energia_kwh_lag12",
    "clientes_facturados_lag1", "clientes_facturados_lag2", "clientes_facturados_lag3",
    "energia_kwh_rolling_3", "energia_kwh_rolling_6",
    "clientes_facturados_rolling_3",
]
TARGET = "energia_kwh"


def wape(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    den = np.sum(np.abs(y_true))
    return float("nan") if den == 0 else float(np.sum(np.abs(y_true - y_pred)) / den)


def smape(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    den = (np.abs(y_true) + np.abs(y_pred)) / 2.0
    mask = den > 0
    return float("nan") if mask.sum() == 0 else float(
        np.mean(np.abs(y_true[mask] - y_pred[mask]) / den[mask])
    )


def all_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    return {
        "MAE": float(mean_absolute_error(y_true, y_pred)),
        "RMSE": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "R2": float(r2_score(y_true, y_pred)),
        "WAPE": wape(y_true, y_pred),
        "sMAPE": smape(y_true, y_pred),
    }


def build_final_pipeline() -> Pipeline:
    pre = ColumnTransformer(
        transformers=[
            ("num", "passthrough", NUM_COLS),
            ("cat", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1), CAT_COLS),
        ]
    )
    return Pipeline([
        ("pre", pre),
        ("mdl", ExtraTreesRegressor(
            n_estimators=80, max_depth=12, n_jobs=-1, random_state=RANDOM_STATE,
        )),
    ])


def fig_real_vs_pred(y_true: np.ndarray, y_pred: np.ndarray, out: Path) -> None:
    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    sample_n = min(20000, len(y_true))
    rng = np.random.default_rng(RANDOM_STATE)
    idx = rng.choice(len(y_true), size=sample_n, replace=False)
    yt, yp = y_true[idx], y_pred[idx]
    pos = (yt > 0) & (yp > 0)
    ax.scatter(yt[pos], yp[pos], s=4, alpha=0.18, color="#3a6ea5")
    lo = max(1.0, float(np.percentile(yt[pos], 1)))
    hi = float(np.percentile(yt[pos], 99.9))
    ax.plot([lo, hi], [lo, hi], color="#d97757", linestyle="--", linewidth=1.0, label="y = x")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("energia_kwh (real)")
    ax.set_ylabel("energia_kwh (predicho)")
    ax.set_title("Real vs predicho — test 2024 (ExtraTrees)")
    ax.legend(loc="upper left")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(out, dpi=120, bbox_inches="tight")
    plt.close(fig)


def fig_residuos(y_true: np.ndarray, y_pred: np.ndarray, out: Path) -> None:
    resid = y_true - y_pred
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    axes[0].hist(resid, bins=80, color="#3a6ea5", edgecolor="white")
    axes[0].axvline(0, color="#d97757", linestyle="--")
    axes[0].set_title("Histograma de residuos (test 2024)")
    axes[0].set_xlabel("residuo (kWh)")
    axes[0].set_xscale("symlog")
    axes[0].grid(True, alpha=0.3)

    axes[1].scatter(y_pred, resid, s=4, alpha=0.15, color="#3a6ea5")
    axes[1].axhline(0, color="#d97757", linestyle="--")
    axes[1].set_xscale("symlog")
    axes[1].set_yscale("symlog")
    axes[1].set_xlabel("predicho (kWh)")
    axes[1].set_ylabel("residuo (kWh)")
    axes[1].set_title("Residuos vs predicción")
    axes[1].grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(out, dpi=120, bbox_inches="tight")
    plt.close(fig)


def fig_importancia(pipe: Pipeline, out: Path) -> pd.DataFrame:
    pre = pipe.named_steps["pre"]
    mdl = pipe.named_steps["mdl"]
    feat_names = NUM_COLS + CAT_COLS
    imp = mdl.feature_importances_
    df_imp = pd.DataFrame({"feature": feat_names, "importance": imp}).sort_values(
        "importance", ascending=False
    ).reset_index(drop=True)
    top = df_imp.head(15).iloc[::-1]
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.barh(top["feature"], top["importance"], color="#3a6ea5")
    ax.set_title("Importancia de variables — ExtraTrees final")
    ax.grid(axis="x", alpha=0.3)
    fig.tight_layout()
    fig.savefig(out, dpi=120, bbox_inches="tight")
    plt.close(fig)
    return df_imp


def main() -> int:
    if not IN_PATH.exists():
        print(f"ERROR: no existe {IN_PATH}")
        return 1
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    df = pd.read_parquet(IN_PATH)
    df["fecha"] = pd.to_datetime(df["fecha"])

    # Train final: hasta fin de 2023. Test final: 2024 completo.
    train = df[df["fecha"] <= pd.Timestamp("2023-12-01")].reset_index(drop=True)
    test = df[df["fecha"] >= pd.Timestamp("2024-01-01")].reset_index(drop=True)

    X_tr, y_tr = train[CAT_COLS + NUM_COLS], train[TARGET].to_numpy()
    X_te, y_te = test[CAT_COLS + NUM_COLS], test[TARGET].to_numpy()

    print(f"Train: {len(train):,} filas ({train.fecha.min().date()} → {train.fecha.max().date()})")
    print(f"Test:  {len(test):,} filas ({test.fecha.min().date()} → {test.fecha.max().date()})")

    pipe = build_final_pipeline()
    pipe.fit(X_tr, y_tr)
    y_pred_tr = pipe.predict(X_tr)
    y_pred_te = pipe.predict(X_te)

    metrics_train = all_metrics(y_tr, y_pred_tr)
    metrics_test = all_metrics(y_te, y_pred_te)

    # Baselines: Dummy y persistencia (energia_kwh_lag1)
    dummy = DummyRegressor(strategy="mean").fit(X_tr, y_tr)
    dummy_pred = dummy.predict(X_te)
    m_dummy = all_metrics(y_te, dummy_pred)

    persistencia_pred = test["energia_kwh_lag1"].to_numpy()
    m_pers = all_metrics(y_te, persistencia_pred)

    # Persistir modelo
    model_path = MODELS_DIR / "modelo_final.joblib"
    joblib.dump(pipe, model_path)

    # Figuras
    fig_real_vs_pred(y_te, y_pred_te, FIG_DIR / "fase2_04_real_vs_predicho.png")
    fig_residuos(y_te, y_pred_te, FIG_DIR / "fase2_05_residuos.png")
    df_imp = fig_importancia(pipe, FIG_DIR / "fase2_06_importancia_variables.png")

    # Persistir predicciones para interpretación
    out_pred = ROOT / "data" / "processed" / "predicciones_test2024.parquet"
    pred_df = test[["fecha"] + CAT_COLS + ["energia_kwh"]].copy()
    pred_df["prediccion"] = y_pred_te
    pred_df["residuo"] = y_te - y_pred_te
    pred_df.to_parquet(out_pred, index=False)

    print("\nMétricas test 2024:")
    for k, v in metrics_test.items():
        print(f"  {k:8s}: {v:,.4f}")
    print(f"  vs Dummy: WAPE_dummy={m_dummy['WAPE']:.3f} | RMSE_dummy={m_dummy['RMSE']:,.0f}")
    print(f"  vs Persistencia (lag1): WAPE={m_pers['WAPE']:.3f} | RMSE={m_pers['RMSE']:,.0f}")

    # Reporte
    lines: list[str] = []
    lines.append("# Fase 2 — Modelo final\n\n")
    lines.append("## 1. Modelo seleccionado\n\n")
    lines.append(
        "**`ExtraTreesRegressor(n_estimators=80, max_depth=12, random_state=42)`**.\n\n"
        "El equipo lo elige porque obtuvo el **menor WAPE promedio** entre los 6 modelos comparados en la validación "
        "expanding-window de 3 folds. Además presenta un gap train−test razonable (≤ 0.05 R²) y tiempos de fit "
        "aceptables (~10–15 s por fold).\n\n"
        "La preferencia por menor WAPE (no por mayor R²) refleja el criterio de negocio: la distribuidora prioriza "
        "error relativo bajo sobre el agregado kWh, no captura de varianza global.\n"
    )

    lines.append("\n## 2. Split de entrenamiento y test final\n\n")
    lines.append(
        f"- Train: **{len(train):,}** filas, {train.fecha.min().date()} → {train.fecha.max().date()} (8 años completos tras lag12).\n"
        f"- Test: **{len(test):,}** filas, 2024-01 → 2024-12 (12 meses, ventana operativa relevante).\n\n"
        "El split es **estrictamente temporal** y coincide con el fold 3 de la validación expanding-window. "
        "Es el horizonte más cercano al uso real de la distribuidora.\n"
    )

    lines.append("\n## 3. Métricas finales\n\n")
    final_tab = pd.DataFrame({
        "Métrica": ["MAE", "RMSE", "R²", "WAPE", "sMAPE"],
        "Train": [metrics_train["MAE"], metrics_train["RMSE"], metrics_train["R2"],
                  metrics_train["WAPE"], metrics_train["sMAPE"]],
        "Test 2024": [metrics_test["MAE"], metrics_test["RMSE"], metrics_test["R2"],
                      metrics_test["WAPE"], metrics_test["sMAPE"]],
    })
    lines.append(final_tab.to_markdown(index=False, floatfmt=",.4f"))
    lines.append("\n\n")

    lines.append("### Comparación con baselines\n\n")
    cmp_tab = pd.DataFrame({
        "Modelo": ["Dummy (media de train)", "Persistencia (lag1)", "ExtraTrees final"],
        "MAE_test": [m_dummy["MAE"], m_pers["MAE"], metrics_test["MAE"]],
        "RMSE_test": [m_dummy["RMSE"], m_pers["RMSE"], metrics_test["RMSE"]],
        "WAPE_test": [m_dummy["WAPE"], m_pers["WAPE"], metrics_test["WAPE"]],
        "R2_test": [m_dummy["R2"], m_pers["R2"], metrics_test["R2"]],
    })
    lines.append(cmp_tab.to_markdown(index=False, floatfmt=",.4f"))
    lines.append("\n\n")
    delta_rmse_pers = (m_pers["RMSE"] - metrics_test["RMSE"]) / m_pers["RMSE"] * 100
    delta_wape_pers = (m_pers["WAPE"] - metrics_test["WAPE"]) / m_pers["WAPE"] * 100
    lines.append(
        f"El modelo final reduce el RMSE en **{delta_rmse_pers:.1f} %** respecto a la "
        f"persistencia simple (lag1) y el WAPE en **{delta_wape_pers:.1f} %**. "
        "El criterio de negocio (mejora ≥20 % de RMSE sobre persistencia) "
        f"{'se cumple' if delta_rmse_pers >= 20 else 'no se cumple'}.\n"
    )

    lines.append("\n## 4. Justificación técnica\n\n")
    lines.append(
        "- **ExtraTrees** captura no linealidades entre el panel categórico y los lags del target sin requerir "
        "OHE de alta cardinalidad (`OrdinalEncoder` mantiene la dimensión en 17 columnas).\n"
        "- Con `max_depth=12` evita memorizar el train (gap R² ≈ 0.015 en fold 3) y mantiene capacidad suficiente "
        "para diferenciar paneles.\n"
        "- 80 árboles es suficiente: subir a 200 mejora marginalmente las métricas y triplica el tiempo de fit.\n"
        "- La predicción para 2024 usa información disponible **antes del primer día del mes t**: lags 1–12, "
        "rolling means de meses previos, y atributos panel. No usa `clientes_facturados` del mes t.\n"
    )

    lines.append("\n## 5. Justificación de negocio\n\n")
    lines.append(
        "Para la distribuidora, los criterios operativos eran (ver `reports/fase2_cliente_objetivo.md`):\n\n"
        f"1. **WAPE ≤ 15 %** → resultado: {metrics_test['WAPE']*100:.1f} % "
        f"{'(cumple)' if metrics_test['WAPE'] <= 0.15 else '(no cumple, ver limitaciones)'}.\n"
        f"2. **Mejora ≥ 20 % RMSE sobre persistencia** → {delta_rmse_pers:.1f} % "
        f"{'(cumple)' if delta_rmse_pers >= 20 else '(no cumple)'}.\n"
        "3. **Sin información del mes t** → cumple por construcción (ver feature list).\n"
        "4. **Interpretabilidad** → la importancia de variables muestra el aporte relativo de los lags, "
        "lo que permite explicar al área comercial qué factor histórico domina cada zona.\n"
    )

    lines.append("\n## 6. Por qué el modelo ya no depende de `clientes_facturados` del mes `t`\n\n")
    lines.append(
        "En Presentación 1 la importancia de `clientes_facturados` (mes t) era de 0.89 — el modelo era "
        "esencialmente una función contable. En Presentación 2 la columna no entra al pipeline.\n\n"
        "Top 10 features por importancia en el modelo final:\n\n"
    )
    lines.append(df_imp.head(10).to_markdown(index=False, floatfmt=",.4f"))
    lines.append("\n\nLas variables más influyentes son históricos de energía: "
                 "`energia_kwh_rolling_6`, `energia_kwh_lag1`, `energia_kwh_rolling_3` y `energia_kwh_lag12`. "
                 "El equipo interpreta esto como evidencia de persistencia reciente y estacionalidad anual, "
                 "sin depender de `clientes_facturados` del mismo mes. "
                 "Toda esa información está disponible para la distribuidora el día 1 del mes t.\n")

    lines.append("\n## 7. Figuras\n\n")
    lines.append("- `reports/Imagenes/fase2_04_real_vs_predicho.png` — log-log de pares reales vs predichos.\n")
    lines.append("- `reports/Imagenes/fase2_05_residuos.png` — histograma de residuos y residuos vs predicción.\n")
    lines.append("- `reports/Imagenes/fase2_06_importancia_variables.png` — top 15 features.\n")

    lines.append("\n## 8. Limitaciones declaradas por el equipo\n\n")
    lines.append(
        "- El horizonte de pronóstico es **t+1 (un mes)**. Para horizontes mayores hay que recursivar el modelo "
        "(predecir t+1, luego usar esa predicción como input para t+2), lo cual amplifica el error.\n"
        "- El dataset agrega duplicados sobre la clave panel (~5 000 grupos). Esta decisión preserva el total kWh "
        "pero oculta la dimensión faltante de la fuente.\n"
        "- El test 2024 incluye los primeros meses de 2024 que el modelo aprende parcialmente vía rolling de 2023; "
        "sin embargo no hay leakage estricto porque rolling se calcula con shift(1).\n"
        "- ExtraTrees no provee intervalos de confianza nativos; para la distribuidora podría sumarse bootstrap o "
        "quantile regression como mejora futura.\n"
    )

    REPORT.write_text("".join(lines), encoding="utf-8")
    json.dump(
        {
            "modelo": "ExtraTreesRegressor",
            "params": {"n_estimators": 80, "max_depth": 12, "random_state": RANDOM_STATE},
            "train_rows": int(len(train)),
            "test_rows": int(len(test)),
            "metrics_train": metrics_train,
            "metrics_test": metrics_test,
            "baseline_dummy": m_dummy,
            "baseline_persistencia_lag1": m_pers,
            "model_path": str(model_path.relative_to(ROOT)),
        },
        open(ROOT / "reports" / "fase2_modelo_final_meta.json", "w"),
        indent=2,
        ensure_ascii=False,
    )

    print(f"\nModelo serializado: {model_path}")
    print(f"Reporte: {REPORT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
