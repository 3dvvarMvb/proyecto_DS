#!/usr/bin/env python3
"""
src/11_validacion_modelos.py
Validación temporal expanding-window con métricas train/test por modelo.

Modelos: Dummy, LinearRegression, Ridge, RandomForest, ExtraTrees, HistGradientBoosting.
XGBoost y LightGBM son opcionales (si están instalados).

Entrada: data/processed/modelo_temporal.parquet
Salida:  reports/fase2_validacion_modelos.md
         reports/Imagenes/fase2_01_comparacion_modelos.png
         reports/Imagenes/fase2_02_train_vs_test.png
         reports/Imagenes/fase2_03_error_por_fold.png
"""
from __future__ import annotations

import json
import time
import warnings
from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import (
    ExtraTreesRegressor,
    HistGradientBoostingRegressor,
    RandomForestRegressor,
)
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler

warnings.filterwarnings("ignore", category=UserWarning)

ROOT = Path(__file__).resolve().parents[1]
IN_PATH = ROOT / "data" / "processed" / "modelo_temporal.parquet"
FIG_DIR = ROOT / "reports" / "Imagenes"
REPORT = ROOT / "reports" / "fase2_validacion_modelos.md"
META = ROOT / "reports" / "fase2_validacion_meta.json"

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
    if den == 0:
        return float("nan")
    return float(np.sum(np.abs(y_true - y_pred)) / den)


def smape(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    den = (np.abs(y_true) + np.abs(y_pred)) / 2.0
    mask = den > 0
    if mask.sum() == 0:
        return float("nan")
    return float(np.mean(np.abs(y_true[mask] - y_pred[mask]) / den[mask]))


def metrics_dict(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    return {
        "MAE": float(mean_absolute_error(y_true, y_pred)),
        "RMSE": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "R2": float(r2_score(y_true, y_pred)),
        "WAPE": wape(y_true, y_pred),
        "sMAPE": smape(y_true, y_pred),
    }


def make_preprocessor_ohe() -> ColumnTransformer:
    return ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), NUM_COLS),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=True), CAT_COLS),
        ],
        sparse_threshold=0.3,
    )


def make_preprocessor_ord() -> ColumnTransformer:
    return ColumnTransformer(
        transformers=[
            ("num", "passthrough", NUM_COLS),
            ("cat", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1), CAT_COLS),
        ]
    )


def build_models() -> list[tuple[str, Pipeline, str]]:
    """Devuelve lista de (nombre, pipeline, familia)."""
    models: list[tuple[str, Pipeline, str]] = []

    models.append((
        "Dummy(media)",
        Pipeline([("pre", "passthrough"), ("mdl", DummyRegressor(strategy="mean"))]),
        "baseline",
    ))
    models.append((
        "LinearRegression",
        Pipeline([("pre", make_preprocessor_ohe()), ("mdl", LinearRegression())]),
        "lineal",
    ))
    models.append((
        "Ridge(alpha=1)",
        Pipeline([("pre", make_preprocessor_ohe()), ("mdl", Ridge(alpha=1.0, random_state=RANDOM_STATE))]),
        "lineal",
    ))
    models.append((
        "RandomForest(n=80,d=12)",
        Pipeline([
            ("pre", make_preprocessor_ord()),
            ("mdl", RandomForestRegressor(
                n_estimators=80, max_depth=12, n_jobs=-1, random_state=RANDOM_STATE,
            )),
        ]),
        "arbol",
    ))
    models.append((
        "ExtraTrees(n=80,d=12)",
        Pipeline([
            ("pre", make_preprocessor_ord()),
            ("mdl", ExtraTreesRegressor(
                n_estimators=80, max_depth=12, n_jobs=-1, random_state=RANDOM_STATE,
            )),
        ]),
        "arbol",
    ))
    models.append((
        "HistGB(lr=0.1,iter=200)",
        Pipeline([
            ("pre", make_preprocessor_ord()),
            ("mdl", HistGradientBoostingRegressor(
                learning_rate=0.1, max_iter=200, max_depth=8,
                random_state=RANDOM_STATE,
            )),
        ]),
        "boost",
    ))

    # Opcionales: XGBoost y LightGBM
    try:
        from xgboost import XGBRegressor
        models.append((
            "XGBoost(n=200,d=6)",
            Pipeline([
                ("pre", make_preprocessor_ord()),
                ("mdl", XGBRegressor(
                    n_estimators=200, max_depth=6, learning_rate=0.1,
                    tree_method="hist", n_jobs=-1, random_state=RANDOM_STATE,
                )),
            ]),
            "boost",
        ))
    except ImportError:
        pass

    try:
        from lightgbm import LGBMRegressor
        models.append((
            "LightGBM(n=200,d=8)",
            Pipeline([
                ("pre", make_preprocessor_ord()),
                ("mdl", LGBMRegressor(
                    n_estimators=200, max_depth=8, learning_rate=0.1,
                    n_jobs=-1, random_state=RANDOM_STATE, verbose=-1,
                )),
            ]),
            "boost",
        ))
    except ImportError:
        pass

    return models


@dataclass
class FoldSpec:
    name: str
    train_end: pd.Timestamp
    val_start: pd.Timestamp
    val_end: pd.Timestamp


def make_folds(df: pd.DataFrame) -> list[FoldSpec]:
    """Expanding window: train hasta 2021, val 2022; train hasta 2022, val 2023;
    train hasta 2023, val 2024.
    """
    folds = [
        FoldSpec("fold1_val2022", pd.Timestamp("2021-12-01"), pd.Timestamp("2022-01-01"), pd.Timestamp("2022-12-01")),
        FoldSpec("fold2_val2023", pd.Timestamp("2022-12-01"), pd.Timestamp("2023-01-01"), pd.Timestamp("2023-12-01")),
        FoldSpec("fold3_val2024", pd.Timestamp("2023-12-01"), pd.Timestamp("2024-01-01"), pd.Timestamp("2024-12-01")),
    ]
    return folds


def run_fold(
    df: pd.DataFrame, fold: FoldSpec, models: list[tuple[str, Pipeline, str]]
) -> list[dict]:
    train = df[df["fecha"] <= fold.train_end].reset_index(drop=True)
    val = df[(df["fecha"] >= fold.val_start) & (df["fecha"] <= fold.val_end)].reset_index(drop=True)
    X_tr, y_tr = train[CAT_COLS + NUM_COLS], train[TARGET].to_numpy()
    X_va, y_va = val[CAT_COLS + NUM_COLS], val[TARGET].to_numpy()

    rows: list[dict] = []
    for name, pipe, familia in models:
        t0 = time.time()
        try:
            pipe.fit(X_tr, y_tr)
            y_pred_tr = pipe.predict(X_tr)
            y_pred_va = pipe.predict(X_va)
            elapsed = time.time() - t0
            m_tr = metrics_dict(y_tr, y_pred_tr)
            m_va = metrics_dict(y_va, y_pred_va)
            rows.append({
                "fold": fold.name,
                "modelo": name,
                "familia": familia,
                "n_train": len(train), "n_val": len(val),
                "fit_s": round(elapsed, 1),
                "MAE_train": m_tr["MAE"], "MAE_test": m_va["MAE"],
                "RMSE_train": m_tr["RMSE"], "RMSE_test": m_va["RMSE"],
                "R2_train": m_tr["R2"], "R2_test": m_va["R2"],
                "WAPE_train": m_tr["WAPE"], "WAPE_test": m_va["WAPE"],
                "sMAPE_train": m_tr["sMAPE"], "sMAPE_test": m_va["sMAPE"],
                "RMSE_gap": m_tr["RMSE"] - m_va["RMSE"],
                "R2_gap": m_tr["R2"] - m_va["R2"],
                "status": "ok",
            })
            print(f"  [{fold.name}] {name:30s} R²_te={m_va['R2']:.3f} WAPE_te={m_va['WAPE']:.3f} "
                  f"R²_tr-te={m_tr['R2']-m_va['R2']:+.3f} ({elapsed:.0f}s)")
        except Exception as exc:
            rows.append({
                "fold": fold.name, "modelo": name, "familia": familia,
                "status": f"error: {exc!r}",
            })
            print(f"  [{fold.name}] {name}: ERROR {exc!r}")
    return rows


def fig_comparacion(df_res: pd.DataFrame, out: Path) -> None:
    agg = df_res.groupby("modelo").agg(
        R2=("R2_test", "mean"),
        WAPE=("WAPE_test", "mean"),
        RMSE=("RMSE_test", "mean"),
    ).reset_index().sort_values("R2", ascending=True)

    fig, axes = plt.subplots(1, 3, figsize=(14, 4.5))
    for ax, metric, asc, label in zip(
        axes,
        ["R2", "WAPE", "RMSE"],
        [False, True, True],
        ["R² (mayor mejor)", "WAPE (menor mejor)", "RMSE (menor mejor)"],
    ):
        s = agg.sort_values(metric, ascending=not asc)
        ax.barh(s["modelo"], s[metric], color="#3a6ea5")
        ax.set_title(label, fontsize=10)
        ax.tick_params(axis="y", labelsize=8)
        ax.grid(axis="x", alpha=0.3)
    fig.suptitle("Comparación de modelos — promedio de 3 folds expanding-window")
    fig.tight_layout()
    fig.savefig(out, dpi=120, bbox_inches="tight")
    plt.close(fig)


def fig_train_vs_test(df_res: pd.DataFrame, out: Path) -> None:
    """Diagnóstico: R² train vs R² test. Gap grande = overfitting."""
    agg = df_res.groupby("modelo").agg(
        R2_train=("R2_train", "mean"),
        R2_test=("R2_test", "mean"),
    ).reset_index().sort_values("R2_test", ascending=True)

    fig, ax = plt.subplots(figsize=(9, 5))
    y = np.arange(len(agg))
    ax.barh(y - 0.2, agg["R2_train"], height=0.4, label="Train", color="#94c47d")
    ax.barh(y + 0.2, agg["R2_test"], height=0.4, label="Test (val)", color="#d97757")
    ax.set_yticks(y)
    ax.set_yticklabels(agg["modelo"])
    ax.axvline(0, color="black", linewidth=0.5)
    ax.set_xlabel("R²")
    ax.set_title("R² train vs test — gap grande indica overfitting")
    ax.legend(loc="lower right")
    ax.grid(axis="x", alpha=0.3)
    fig.tight_layout()
    fig.savefig(out, dpi=120, bbox_inches="tight")
    plt.close(fig)


def fig_error_por_fold(df_res: pd.DataFrame, out: Path) -> None:
    pivot = df_res.pivot(index="modelo", columns="fold", values="WAPE_test").sort_index()
    fig, ax = plt.subplots(figsize=(10, 5))
    pivot.plot(kind="bar", ax=ax, colormap="viridis", width=0.8)
    ax.set_ylabel("WAPE test")
    ax.set_title("WAPE por fold (expanding window)")
    ax.legend(title="fold", loc="upper right", fontsize=8)
    ax.grid(axis="y", alpha=0.3)
    plt.xticks(rotation=30, ha="right", fontsize=8)
    fig.tight_layout()
    fig.savefig(out, dpi=120, bbox_inches="tight")
    plt.close(fig)


def df_to_md(df: pd.DataFrame) -> str:
    return df.to_markdown(index=False, floatfmt=",.4f")


def main() -> int:
    if not IN_PATH.exists():
        print(f"ERROR: no existe {IN_PATH}. Ejecutar primero src/10_features_temporales.py")
        return 1
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    df = pd.read_parquet(IN_PATH)
    df["fecha"] = pd.to_datetime(df["fecha"])
    print(f"Dataset: {len(df):,} filas, {df['fecha'].min().date()} → {df['fecha'].max().date()}")

    models = build_models()
    print(f"Modelos a comparar: {len(models)}")
    for n, _, _ in models:
        print(f"  - {n}")

    folds = make_folds(df)
    all_rows: list[dict] = []
    for fold in folds:
        print(f"\n== Fold {fold.name} | train ≤ {fold.train_end.date()} | val {fold.val_start.date()}–{fold.val_end.date()} ==")
        all_rows.extend(run_fold(df, fold, models))

    df_res = pd.DataFrame(all_rows)
    df_ok = df_res[df_res["status"] == "ok"].copy()

    fig_comparacion(df_ok, FIG_DIR / "fase2_01_comparacion_modelos.png")
    fig_train_vs_test(df_ok, FIG_DIR / "fase2_02_train_vs_test.png")
    fig_error_por_fold(df_ok, FIG_DIR / "fase2_03_error_por_fold.png")

    df_ok.to_csv(ROOT / "reports" / "fase2_validacion_resultados.csv", index=False)
    META.write_text(json.dumps({
        "n_filas": len(df), "n_modelos": len(models),
        "modelos": [n for n, _, _ in models],
        "folds": [{"name": f.name, "train_end": str(f.train_end.date()),
                   "val_start": str(f.val_start.date()), "val_end": str(f.val_end.date())} for f in folds],
    }, indent=2, ensure_ascii=False), encoding="utf-8")

    # Reporte md
    lines: list[str] = []
    lines.append("# Fase 2 — Validación temporal y comparación de modelos\n\n")
    lines.append("## 1. Estrategia de validación\n\n")
    lines.append(
        "Validación temporal **expanding-window** con 3 folds. En cada fold, el conjunto de entrenamiento "
        "acumula meses anteriores y el conjunto de validación es el año siguiente completo.\n\n"
    )
    fold_tab = pd.DataFrame([{
        "fold": f.name,
        "train_hasta": f.train_end.date(),
        "val_desde": f.val_start.date(),
        "val_hasta": f.val_end.date(),
    } for f in folds])
    lines.append(fold_tab.to_markdown(index=False))
    lines.append("\n\n")
    lines.append(
        "Esta estrategia respeta el orden temporal y nunca usa meses futuros para entrenar. "
        "El fold 3 (`val2024`) actúa también como **test final** porque es la ventana más cercana "
        "al horizonte operativo de la distribuidora.\n\n"
    )
    lines.append("## 2. Modelos comparados\n\n")
    families = pd.DataFrame([{"modelo": n, "familia": fam} for n, _, fam in models])
    lines.append(families.to_markdown(index=False))
    lines.append("\n\n")
    not_installed = []
    try:
        import xgboost  # noqa: F401
    except ImportError:
        not_installed.append("XGBoost")
    try:
        import lightgbm  # noqa: F401
    except ImportError:
        not_installed.append("LightGBM")
    if not_installed:
        lines.append(f"Modelos opcionales no instalados (no se ejecutaron): {', '.join(not_installed)}.\n\n")

    lines.append("## 3. Resultados por fold\n\n")
    cols_show = ["fold", "modelo", "R2_train", "R2_test", "RMSE_test", "MAE_test",
                 "WAPE_test", "sMAPE_test", "R2_gap", "fit_s"]
    lines.append(df_ok[cols_show].to_markdown(index=False, floatfmt=",.4f"))
    lines.append("\n\n")

    lines.append("## 4. Promedio por modelo (3 folds)\n\n")
    avg = df_ok.groupby("modelo").agg(
        R2_train=("R2_train", "mean"),
        R2_test=("R2_test", "mean"),
        RMSE_test=("RMSE_test", "mean"),
        MAE_test=("MAE_test", "mean"),
        WAPE_test=("WAPE_test", "mean"),
        sMAPE_test=("sMAPE_test", "mean"),
        R2_gap=("R2_gap", "mean"),
    ).reset_index().sort_values("WAPE_test")
    lines.append(avg.to_markdown(index=False, floatfmt=",.4f"))
    lines.append("\n\n")

    best_row = avg.iloc[0]
    lines.append(
        f"Modelo con menor WAPE promedio: **{best_row['modelo']}** "
        f"(R²_test={best_row['R2_test']:.3f}, WAPE_test={best_row['WAPE_test']:.3f}, "
        f"R²_gap={best_row['R2_gap']:+.3f}).\n\n"
    )

    lines.append("## 5. Diagnóstico de underfitting y overfitting\n\n")
    underfit = avg[avg["R2_train"] < 0.5]
    overfit = avg[avg["R2_gap"] > 0.10]
    healthy = avg[(avg["R2_gap"] <= 0.10) & (avg["R2_train"] >= 0.5)]

    lines.append(
        "El diagnóstico se hace comparando R² en train y R² en test, en lugar de mirar solo R²_test:\n\n"
        "- **R²_train < 0.5** sugiere underfitting (el modelo no aprende ni los datos de entrenamiento).\n"
        "- **R²_train − R²_test > 0.10** sugiere overfitting (memoriza train pero falla en val).\n"
        "- Gap pequeño + R²_test razonable → modelo que generaliza.\n\n"
    )
    if len(underfit):
        lines.append("**Modelos con señales de underfitting:**\n\n")
        lines.append(underfit[["modelo", "R2_train", "R2_test", "WAPE_test"]].to_markdown(index=False, floatfmt=",.4f"))
        lines.append("\n\n")
    else:
        lines.append("Sin modelos con señales claras de underfitting.\n\n")

    if len(overfit):
        lines.append("**Modelos con señales de overfitting:**\n\n")
        lines.append(overfit[["modelo", "R2_train", "R2_test", "R2_gap", "WAPE_test"]].to_markdown(index=False, floatfmt=",.4f"))
        lines.append("\n\n")
    else:
        lines.append("Sin modelos con señales claras de overfitting.\n\n")

    if len(healthy):
        lines.append("**Modelos que generalizan razonablemente:**\n\n")
        lines.append(healthy[["modelo", "R2_train", "R2_test", "R2_gap", "WAPE_test"]].to_markdown(index=False, floatfmt=",.4f"))
        lines.append("\n\n")

    lines.append(
        "El criterio de selección **no es R² máximo** sino la combinación de: "
        "WAPE_test bajo, gap train−test bajo y consistencia entre folds.\n\n"
        "Medidas para controlar sobreajuste aplicadas en esta etapa:\n\n"
        "1. **Validación temporal expanding-window** (no shuffle, no random split).\n"
        "2. **Profundidad limitada** en árboles (max_depth=12) y boosting (max_depth=8).\n"
        "3. **Regularización** Ridge para modelos lineales.\n"
        "4. **Comparación contra baseline Dummy** para detectar señales espurias.\n"
        "5. **Features rezagadas** (no se usa información del mes t).\n"
    )

    lines.append("\n## 6. Figuras\n\n")
    lines.append("- `reports/Imagenes/fase2_01_comparacion_modelos.png` — promedio de R², WAPE, RMSE por modelo.\n")
    lines.append("- `reports/Imagenes/fase2_02_train_vs_test.png` — R² train vs test por modelo (gap = overfit).\n")
    lines.append("- `reports/Imagenes/fase2_03_error_por_fold.png` — WAPE de cada modelo en cada fold.\n")

    lines.append("\n## 7. Conclusión técnica del equipo\n\n")
    lines.append(
        f"Tras evaluar {len(models)} modelos en 3 ventanas temporales, el equipo decide priorizar "
        f"`{best_row['modelo']}` como candidato principal para Fase 2. "
        "La justificación detallada y la entrega del modelo final se trabajan en `src/12_modelo_final.py` "
        "y `reports/fase2_modelo_final.md`.\n"
    )

    REPORT.write_text("".join(lines), encoding="utf-8")
    print(f"\nReporte: {REPORT}")
    print(f"Resultados CSV: reports/fase2_validacion_resultados.csv")
    print(f"Mejor modelo (WAPE menor): {best_row['modelo']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
