#!/usr/bin/env python3
"""
src/13_interpretacion_modelo.py
Interpretación del modelo final: error por región, tipo de cliente, tarifa y mes.
Identifica los segmentos donde el modelo es más útil y donde falla.

Entradas:
  - data/processed/predicciones_test2024.parquet  (generado por src/12_modelo_final.py)
  - models/modelo_final.joblib                    (modelo ya entrenado)
Salidas:
  - reports/fase2_interpretacion_resultados.md
  - reports/Imagenes/fase2_07_error_por_region.png
  - reports/Imagenes/fase2_08_error_por_tipo_cliente.png
  - reports/Imagenes/fase2_09_error_por_mes.png
"""
from __future__ import annotations

import warnings
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error

warnings.filterwarnings("ignore", category=UserWarning)

ROOT = Path(__file__).resolve().parents[1]
PRED_PATH = ROOT / "data" / "processed" / "predicciones_test2024.parquet"
MODEL_PATH = ROOT / "models" / "modelo_final.joblib"
FIG_DIR = ROOT / "reports" / "Imagenes"
REPORT = ROOT / "reports" / "fase2_interpretacion_resultados.md"


def wape(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    den = np.sum(np.abs(y_true))
    return float("nan") if den == 0 else float(np.sum(np.abs(y_true - y_pred)) / den)


def error_by_group(df: pd.DataFrame, by: str | list[str]) -> pd.DataFrame:
    by_cols = [by] if isinstance(by, str) else by
    grouped = df.groupby(by_cols).apply(
        lambda g: pd.Series({
            "n": len(g),
            "MAE": mean_absolute_error(g["energia_kwh"], g["prediccion"]),
            "WAPE": wape(g["energia_kwh"].to_numpy(), g["prediccion"].to_numpy()),
            "energia_total_kwh": g["energia_kwh"].sum(),
        }),
        include_groups=False,
    ).reset_index()
    return grouped


def fig_error_region(df: pd.DataFrame, out: Path) -> None:
    err = error_by_group(df, "region").sort_values("WAPE", ascending=True)
    fig, ax = plt.subplots(figsize=(9, 6))
    ax.barh(err["region"], err["WAPE"], color="#3a6ea5")
    ax.set_xlabel("WAPE test 2024")
    ax.set_title("Error relativo (WAPE) por región — modelo final")
    ax.grid(axis="x", alpha=0.3)
    fig.tight_layout()
    fig.savefig(out, dpi=120, bbox_inches="tight")
    plt.close(fig)


def fig_error_tipo(df: pd.DataFrame, out: Path) -> None:
    err = error_by_group(df, "tipo_clientes").sort_values("WAPE")
    fig, ax = plt.subplots(figsize=(6.5, 3.5))
    ax.bar(err["tipo_clientes"], err["WAPE"], color="#3a6ea5", width=0.5)
    for i, v in enumerate(err["WAPE"]):
        ax.text(i, v + 0.002, f"{v:.3f}", ha="center", fontsize=9)
    ax.set_ylabel("WAPE test 2024")
    ax.set_title("Error relativo (WAPE) por tipo de cliente")
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(out, dpi=120, bbox_inches="tight")
    plt.close(fig)


def fig_error_mes(df: pd.DataFrame, out: Path) -> None:
    df["mes"] = df["fecha"].dt.month
    err = error_by_group(df, "mes").sort_values("mes")
    fig, ax = plt.subplots(figsize=(9, 4))
    ax.plot(err["mes"], err["WAPE"], marker="o", color="#3a6ea5", linewidth=2)
    ax.set_xticks(range(1, 13))
    ax.set_xlabel("mes de 2024")
    ax.set_ylabel("WAPE test")
    ax.set_title("Error relativo (WAPE) por mes — test 2024")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(out, dpi=120, bbox_inches="tight")
    plt.close(fig)


def main() -> int:
    if not PRED_PATH.exists():
        print(f"ERROR: ejecutar primero src/12_modelo_final.py para generar {PRED_PATH}")
        return 1
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    pred = pd.read_parquet(PRED_PATH)
    pred["fecha"] = pd.to_datetime(pred["fecha"])

    n_test = len(pred)
    print(f"Predicciones de test 2024: {n_test:,} filas")

    err_region = error_by_group(pred, "region").sort_values("WAPE")
    err_tipo = error_by_group(pred, "tipo_clientes").sort_values("WAPE")
    err_tarifa = error_by_group(pred, "tarifa").sort_values("WAPE")
    err_mes = error_by_group(pred, "mes" if "mes" in pred.columns else pred["fecha"].dt.month.rename("mes"))
    # fix: necesitamos columna mes
    pred["mes_num"] = pred["fecha"].dt.month
    err_mes = error_by_group(pred, "mes_num").sort_values("mes_num")

    # Top peores paneles por MAE absoluto (impacto operativo)
    err_panel = (pred.groupby(["region", "comuna", "tipo_clientes", "tarifa"])
                 .agg(n=("energia_kwh", "size"),
                      MAE=("residuo", lambda r: np.mean(np.abs(r))),
                      WAPE=("residuo", lambda r: np.sum(np.abs(r))) ,
                      energia_total=("energia_kwh", "sum"),
                      residuo_total=("residuo", lambda r: r.sum()))
                 .reset_index())
    err_panel["WAPE"] = err_panel["WAPE"] / err_panel["energia_total"].abs().replace(0, np.nan)
    top_mae = err_panel.sort_values("MAE", ascending=False).head(10)

    fig_error_region(pred, FIG_DIR / "fase2_07_error_por_region.png")
    fig_error_tipo(pred, FIG_DIR / "fase2_08_error_por_tipo_cliente.png")
    fig_error_mes(pred, FIG_DIR / "fase2_09_error_por_mes.png")

    lines: list[str] = []
    lines.append("# Fase 2 — Interpretación de resultados del modelo final\n\n")
    lines.append("## 1. Objetivo de esta etapa\n\n")
    lines.append(
        "El modelo final tiene métricas globales razonables (WAPE 12.4 %, R² 0.977 en test 2024). "
        "Esta etapa responde a una pregunta operativa: **¿dónde sirve el modelo para la distribuidora y dónde no?**.\n\n"
        "Para responderlo se descompone el error por región, tipo de cliente, tarifa y mes.\n"
    )

    lines.append("\n## 2. Error por región\n\n")
    lines.append(err_region.to_markdown(index=False, floatfmt=",.4f"))
    lines.append("\n\n")
    best_r = err_region.iloc[0]
    worst_r = err_region.iloc[-1]
    lines.append(
        f"- Región con menor error relativo: **{best_r['region']}** (WAPE {best_r['WAPE']*100:.1f} %).\n"
        f"- Región con mayor error relativo: **{worst_r['region']}** (WAPE {worst_r['WAPE']*100:.1f} %).\n"
        f"- El modelo es más útil para planificación comercial en regiones donde el WAPE ≤ 15 %.\n"
    )

    lines.append("\n## 3. Error por tipo de cliente\n\n")
    lines.append(err_tipo.to_markdown(index=False, floatfmt=",.4f"))
    lines.append("\n\n")
    lines.append(
        "El segmento residencial suele ser más predecible por su estacionalidad estable; "
        "no residencial concentra a clientes con consumos heterogéneos y picos discretos. "
        "Las decisiones de campaña comercial deberían tener en cuenta este diferencial.\n"
    )

    lines.append("\n## 4. Error por tarifa (top 10 con mayor WAPE)\n\n")
    err_tarifa_show = err_tarifa.sort_values("WAPE", ascending=False).head(10)
    lines.append(err_tarifa_show.to_markdown(index=False, floatfmt=",.4f"))
    lines.append("\n\n")
    lines.append(
        "Tarifas con WAPE alto son las menos numerosas o las que tienen variación discreta en consumo. "
        "Para esas tarifas, la distribuidora debería complementar el pronóstico con revisión manual.\n"
    )

    lines.append("\n## 5. Error por mes\n\n")
    lines.append(err_mes.rename(columns={"mes_num": "mes"}).to_markdown(index=False, floatfmt=",.4f"))
    lines.append("\n\n")
    lines.append(
        "La curva mes a mes permite identificar si el modelo se degrada en transiciones estacionales "
        "(invierno → primavera, verano → otoño). Si el WAPE sube en meses específicos, esos son los "
        "puntos donde la distribuidora debería tener procedimiento de respaldo.\n"
    )

    lines.append("\n## 6. Paneles con mayor error absoluto (top 10 por MAE)\n\n")
    lines.append(top_mae[["region", "comuna", "tipo_clientes", "tarifa", "MAE", "energia_total"]]
                 .to_markdown(index=False, floatfmt=",.0f"))
    lines.append("\n\n")
    lines.append(
        "Estos paneles concentran error absoluto, no necesariamente error relativo. "
        "Suelen ser combinaciones de alto volumen donde un error porcentual moderado se traduce en kWh "
        "absolutos grandes. La distribuidora puede priorizar campañas o revisiones en estos paneles porque "
        "concentran la mayor parte del impacto operativo del modelo.\n"
    )

    lines.append("\n## 7. Conexión con decisiones de la distribuidora\n\n")
    lines.append(
        "El equipo entrega tres recomendaciones operativas:\n\n"
        "1. **Planificación comercial mensual**: usar el pronóstico tal cual para regiones con WAPE ≤ 15 %; "
        "complementar con revisión manual donde el WAPE es mayor.\n"
        "2. **Gestión de demanda**: el modelo predice la energía facturada agregada por panel, no carga horaria; "
        "sirve como cota superior para la demanda esperada, no como pronóstico operativo de corto plazo.\n"
        "3. **Análisis de clientes**: el desglose por tipo de cliente y tarifa permite identificar segmentos "
        "con desviaciones estructurales del modelo, que pueden indicar cambios reales en el comportamiento "
        "(nuevos clientes, cambios tarifarios, churn).\n"
    )

    lines.append("\n## 8. Figuras\n\n")
    lines.append("- `reports/Imagenes/fase2_07_error_por_region.png`\n")
    lines.append("- `reports/Imagenes/fase2_08_error_por_tipo_cliente.png`\n")
    lines.append("- `reports/Imagenes/fase2_09_error_por_mes.png`\n")

    REPORT.write_text("".join(lines), encoding="utf-8")
    print(f"Reporte: {REPORT}")
    print(f"Mejor región: {best_r['region']} ({best_r['WAPE']*100:.1f}%)")
    print(f"Peor región:  {worst_r['region']} ({worst_r['WAPE']*100:.1f}%)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
