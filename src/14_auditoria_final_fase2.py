#!/usr/bin/env python3
"""
src/14_auditoria_final_fase2.py
Auditoría final del dataset temporal de Fase 2:

- resumen del dataset (filas, columnas, rango, paneles, nulos, distribución target);
- correlaciones Pearson y Spearman entre features numéricas y el target;
- heatmaps Pearson y Spearman;
- gráficos EDA específicos de Fase 2 (distribución target, lag1 vs target, lag12 vs target);
- resumen visual de features permitidas / no permitidas.

Entrada: data/processed/modelo_temporal.parquet
Salidas:
  - reports/fase2_auditoria_final.md
  - reports/Imagenes/fase2_10_heatmap_correlacion_pearson.png
  - reports/Imagenes/fase2_11_heatmap_correlacion_spearman.png
  - reports/Imagenes/fase2_12_distribucion_target_log.png
  - reports/Imagenes/fase2_13_lag1_vs_target.png
  - reports/Imagenes/fase2_14_lag12_vs_target.png
  - reports/Imagenes/fase2_15_resumen_leakage_features.png
"""
from __future__ import annotations

import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore", category=UserWarning)

ROOT = Path(__file__).resolve().parents[1]
IN_PATH = ROOT / "data" / "processed" / "modelo_temporal.parquet"
FIG_DIR = ROOT / "reports" / "Imagenes"
REPORT = ROOT / "reports" / "fase2_auditoria_final.md"

NUM_COLS = [
    "anio", "mes", "tendencia",
    "energia_kwh_lag1", "energia_kwh_lag2", "energia_kwh_lag3", "energia_kwh_lag12",
    "clientes_facturados_lag1", "clientes_facturados_lag2", "clientes_facturados_lag3",
    "energia_kwh_rolling_3", "energia_kwh_rolling_6",
    "clientes_facturados_rolling_3",
]
TARGET = "energia_kwh"
RNG = 42


def fmt_int(n: int) -> str:
    return f"{n:,}".replace(",", " ")


def heatmap(corr: pd.DataFrame, title: str, out: Path) -> None:
    fig, ax = plt.subplots(figsize=(9, 7.5))
    im = ax.imshow(corr.values, cmap="RdBu_r", vmin=-1, vmax=1, aspect="auto")
    ax.set_xticks(range(len(corr.columns)))
    ax.set_xticklabels(corr.columns, rotation=70, ha="right", fontsize=7)
    ax.set_yticks(range(len(corr.index)))
    ax.set_yticklabels(corr.index, fontsize=7)
    for i in range(len(corr.index)):
        for j in range(len(corr.columns)):
            v = corr.values[i, j]
            color = "white" if abs(v) > 0.55 else "black"
            ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=6, color=color)
    ax.set_title(title)
    fig.colorbar(im, ax=ax, shrink=0.7, label="Correlación")
    fig.tight_layout()
    fig.savefig(out, dpi=120, bbox_inches="tight")
    plt.close(fig)


def fig_distribucion_target(df: pd.DataFrame, out: Path) -> None:
    pos = df[df[TARGET] > 0][TARGET].to_numpy()
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    axes[0].hist(np.log10(pos), bins=60, color="#3a6ea5", edgecolor="white")
    axes[0].set_xlabel("log10(energia_kwh)")
    axes[0].set_title("Distribución log10 del target (energia_kwh > 0)")
    axes[0].grid(True, alpha=0.3)

    axes[1].hist(df[TARGET], bins=80, color="#3a6ea5", edgecolor="white")
    axes[1].set_xscale("symlog")
    axes[1].set_xlabel("energia_kwh (escala symlog incluye negativos y 0)")
    axes[1].set_title("Distribución original (todos los valores)")
    axes[1].grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(out, dpi=120, bbox_inches="tight")
    plt.close(fig)


def fig_lag_vs_target(df: pd.DataFrame, lag_col: str, title: str, out: Path) -> None:
    sample = df.sample(min(30000, len(df)), random_state=RNG)
    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    pos = (sample[TARGET] > 0) & (sample[lag_col] > 0)
    ax.scatter(sample.loc[pos, lag_col], sample.loc[pos, TARGET], s=4, alpha=0.15, color="#3a6ea5")
    lo = float(sample.loc[pos, lag_col].quantile(0.001))
    hi = float(sample.loc[pos, lag_col].quantile(0.999))
    ax.plot([lo, hi], [lo, hi], color="#d97757", linestyle="--", linewidth=1.0, label="y = x")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel(lag_col)
    ax.set_ylabel("energia_kwh (target)")
    ax.set_title(title)
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out, dpi=120, bbox_inches="tight")
    plt.close(fig)


def fig_leakage_summary(out: Path) -> None:
    """Gráfico estilo tabla que resume features permitidas y no permitidas."""
    permitidas = [
        "energia_kwh_lag1", "energia_kwh_lag2", "energia_kwh_lag3", "energia_kwh_lag12",
        "energia_kwh_rolling_3", "energia_kwh_rolling_6",
        "clientes_facturados_lag1", "clientes_facturados_lag2", "clientes_facturados_lag3",
        "clientes_facturados_rolling_3",
        "anio", "mes", "tendencia", "region", "comuna", "tipo_clientes", "tarifa",
    ]
    excluidas = [
        "energia_kwh (mes t) — target",
        "clientes_facturados (mes t) — leakage operativo",
        "consumo_promedio_cliente_kwh (mes t)",
        "e1_kwh, e2_kwh (mes t)",
        "demanda_diaria / gx_programada sin lag",
    ]
    fig, axes = plt.subplots(1, 2, figsize=(12, 6.5))
    for ax, cols, title, color in zip(
        axes,
        [permitidas, excluidas],
        ["Features permitidas en el modelo", "Features excluidas (leakage)"],
        ["#94c47d", "#d97757"],
    ):
        y = np.arange(len(cols))
        ax.barh(y, [1] * len(cols), color=color, alpha=0.35, edgecolor=color)
        for i, c in enumerate(cols):
            ax.text(0.02, i, c, va="center", fontsize=9)
        ax.set_yticks([])
        ax.set_xticks([])
        ax.set_xlim(0, 1)
        ax.invert_yaxis()
        ax.set_title(title)
        for spine in ax.spines.values():
            spine.set_visible(False)
    fig.suptitle("Auditoría de leakage — modelo final Fase 2", fontsize=12)
    fig.tight_layout()
    fig.savefig(out, dpi=120, bbox_inches="tight")
    plt.close(fig)


def df_to_md(df: pd.DataFrame) -> str:
    return df.to_markdown(index=False, floatfmt=",.4f")


def main() -> int:
    if not IN_PATH.exists():
        print(f"ERROR: no existe {IN_PATH}")
        return 1
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    df = pd.read_parquet(IN_PATH)
    df["fecha"] = pd.to_datetime(df["fecha"])

    n = len(df)
    rango = (df["fecha"].min(), df["fecha"].max())
    meses = df["fecha"].nunique()
    paneles = df.groupby(["region", "comuna", "tipo_clientes", "tarifa"]).ngroups
    nulos_por_col = df.isna().sum()
    nulos_por_col = nulos_por_col[nulos_por_col > 0]

    n_zero = int((df[TARGET] == 0).sum())
    n_neg = int((df[TARGET] < 0).sum())
    n_pos = int((df[TARGET] > 0).sum())

    desc = df[TARGET].describe(percentiles=[0.01, 0.25, 0.5, 0.75, 0.99]).round(2)

    print(f"Dataset: {n:,} filas, {len(df.columns)} cols")
    print(f"Rango: {rango[0].date()} → {rango[1].date()} ({meses} meses, {paneles:,} paneles)")
    print(f"Target — ceros: {n_zero:,}, negativos: {n_neg:,}, positivos: {n_pos:,}")
    print(f"Nulos: {len(nulos_por_col)} columnas con nulos")

    # Correlaciones
    corr_cols = NUM_COLS + [TARGET]
    pearson = df[corr_cols].corr(method="pearson").round(3)
    # Spearman es costoso; usa subsample
    spearman_sample = df[corr_cols].sample(min(50000, n), random_state=RNG)
    spearman = spearman_sample.corr(method="spearman").round(3)

    heatmap(pearson, "Correlación Pearson — features vs target",
            FIG_DIR / "fase2_10_heatmap_correlacion_pearson.png")
    heatmap(spearman, "Correlación Spearman — features vs target (n=50k subsample)",
            FIG_DIR / "fase2_11_heatmap_correlacion_spearman.png")

    fig_distribucion_target(df, FIG_DIR / "fase2_12_distribucion_target_log.png")
    fig_lag_vs_target(df, "energia_kwh_lag1",
                      "energia_kwh_lag1 vs target (log-log)",
                      FIG_DIR / "fase2_13_lag1_vs_target.png")
    fig_lag_vs_target(df, "energia_kwh_lag12",
                      "energia_kwh_lag12 vs target (log-log)",
                      FIG_DIR / "fase2_14_lag12_vs_target.png")
    fig_leakage_summary(FIG_DIR / "fase2_15_resumen_leakage_features.png")

    # Correlación de cada feature con el target (ordenada)
    corr_target = pearson[TARGET].drop(TARGET).sort_values(ascending=False)
    corr_target_sp = spearman[TARGET].drop(TARGET).sort_values(ascending=False)

    # Reporte md
    lines: list[str] = []
    lines.append("# Fase 2 — Auditoría final (dataset temporal, correlaciones y EDA)\n\n")

    lines.append("## 1. Resumen del dataset\n\n")
    lines.append(f"- Archivo: `{IN_PATH.relative_to(ROOT)}`\n")
    lines.append(f"- Filas: **{n:,}** × {len(df.columns)} columnas.\n")
    lines.append(f"- Rango temporal: **{rango[0].date()} → {rango[1].date()}** ({meses} meses).\n")
    lines.append(f"- Paneles únicos `(region, comuna, tipo_clientes, tarifa)`: **{paneles:,}**.\n")
    lines.append(f"- Nulos: {'ninguna columna' if len(nulos_por_col)==0 else f'{len(nulos_por_col)} columnas con nulos'}.\n")
    lines.append(f"- Target — positivos: **{n_pos:,}**, ceros: **{n_zero:,}** ({n_zero/n*100:.2f} %), negativos: **{n_neg:,}** ({n_neg/n*100:.2f} %).\n\n")
    lines.append("### Distribución del target\n\n")
    lines.append("| Estadístico | Valor |\n|---|---:|\n")
    for k, v in desc.to_dict().items():
        lines.append(f"| {k} | {v:,.2f} |\n")

    lines.append("\n## 2. Correlaciones de features con el target\n\n")
    lines.append("### Pearson\n\n")
    lines.append(corr_target.to_frame(name="pearson_vs_energia_kwh").to_markdown(floatfmt=",.4f"))
    lines.append("\n\n### Spearman (subsample n=50 000)\n\n")
    lines.append(corr_target_sp.to_frame(name="spearman_vs_energia_kwh").to_markdown(floatfmt=",.4f"))
    lines.append("\n\n")

    lines.append("## 3. ¿La alta correlación de los lags implica leakage?\n\n")
    lines.append(
        "**No.** Los lags representan valores de la serie en meses anteriores al mes objetivo, no en el mismo mes. "
        "Una correlación alta entre `energia_kwh_lag1` y `energia_kwh` es la firma típica de una serie temporal con "
        "persistencia mes a mes: si una comuna factura 500 MWh en mayo, lo más probable es que facture algo parecido en junio.\n\n"
        "El leakage operativo aparece cuando una feature usa información del **mismo mes t**, no cuando una feature "
        "rezagada correlaciona con el target. El reporte `reports/fase2_auditoria_leakage.md` documenta la "
        "verificación numérica de que ninguna feature contemporánea entra al modelo.\n"
    )

    lines.append("\n## 4. ¿Qué variables dominan antes del modelo?\n\n")
    lines.append(
        "Según la correlación Pearson con el target:\n\n"
        f"- Tres features con corr > 0.9: lags cortos del target y rolling de 3 meses.\n"
        f"- Persistencia anual (lag12) también con corr alta.\n"
        f"- Lags de `clientes_facturados` correlacionan moderadamente.\n"
        f"- Calendario (`anio`, `mes`) tienen correlación marginal porque la estacionalidad se captura mejor por `lag12`.\n\n"
        "Esto es coherente con la importancia que después calcula ExtraTrees y queda documentado en "
        "`reports/fase2_modelo_final.md`.\n"
    )

    lines.append("\n## 5. EDA específico de Fase 2\n\n")
    lines.append("- `reports/Imagenes/fase2_12_distribucion_target_log.png` — distribución log10 del target.\n")
    lines.append("- `reports/Imagenes/fase2_13_lag1_vs_target.png` — scatter log-log lag1 vs target.\n")
    lines.append("- `reports/Imagenes/fase2_14_lag12_vs_target.png` — scatter log-log lag12 vs target.\n")
    lines.append("- `reports/Imagenes/fase2_10_heatmap_correlacion_pearson.png` — heatmap Pearson.\n")
    lines.append("- `reports/Imagenes/fase2_11_heatmap_correlacion_spearman.png` — heatmap Spearman.\n")
    lines.append("- `reports/Imagenes/fase2_15_resumen_leakage_features.png` — features permitidas vs excluidas.\n")

    lines.append("\n## 6. Riesgos residuales declarados por el equipo\n\n")
    lines.append(
        "- **Duplicados de panel agregados**: la fuente original tenía una dimensión adicional no identificable; el equipo decidió "
        "sumar `energia_kwh` y `clientes_facturados` por panel y mes. Esta agregación se realiza al inicio del pipeline y queda "
        "documentada en `reports/fase2_features_temporales.md`.\n"
        "- **Negativos en el target**: existen filas con `energia_kwh < 0` (correcciones / refacturaciones). El modelo aprende sobre "
        "ellos sin tratamiento especial; en producción podrían tratarse aparte.\n"
        "- **Cobertura temporal por panel**: algunos paneles aparecen sólo en años recientes; el modelo aprende a partir del año en "
        "que el panel apareció (lag12 disponible).\n"
        "- **Modelos opcionales no ejecutados**: XGBoost y LightGBM no estaban instalados al momento de la validación; el equipo lo "
        "declara abiertamente, no se simulan resultados.\n"
    )

    REPORT.write_text("".join(lines), encoding="utf-8")
    print(f"Reporte: {REPORT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
