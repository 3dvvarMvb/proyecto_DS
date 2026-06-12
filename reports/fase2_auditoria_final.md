# Fase 2 — Auditoría final (dataset temporal, correlaciones y EDA)

## 1. Resumen del dataset

- Archivo: `data/processed/modelo_temporal.parquet`
- Filas: **428,396** × 19 columnas.
- Rango temporal: **2016-01-01 → 2024-12-01** (108 meses).
- Paneles únicos `(region, comuna, tipo_clientes, tarifa)`: **4,674**.
- Nulos: ninguna columna.
- Target — positivos: **416,812**, ceros: **10,506** (2.45 %), negativos: **1,078** (0.25 %).

### Distribución del target

| Estadístico | Valor |
|---|---:|
| count | 428,396.00 |
| mean | 537,866.14 |
| std | 2,297,296.51 |
| min | -4,812,180.00 |
| 1% | 0.00 |
| 25% | 7,167.00 |
| 50% | 30,798.00 |
| 75% | 172,936.00 |
| 99% | 10,832,351.20 |
| max | 112,039,986.00 |

## 2. Correlaciones de features con el target

### Pearson

|                               |   pearson_vs_energia_kwh |
|:------------------------------|-------------------------:|
| energia_kwh_lag1              |                   0.9720 |
| energia_kwh_rolling_3         |                   0.9680 |
| energia_kwh_lag12             |                   0.9680 |
| energia_kwh_rolling_6         |                   0.9660 |
| energia_kwh_lag2              |                   0.9540 |
| energia_kwh_lag3              |                   0.9460 |
| clientes_facturados_lag1      |                   0.8140 |
| clientes_facturados_rolling_3 |                   0.8130 |
| clientes_facturados_lag2      |                   0.8080 |
| clientes_facturados_lag3      |                   0.8070 |
| mes                           |                  -0.0070 |
| tendencia                     |                  -0.0370 |
| anio                          |                  -0.0370 |

### Spearman (subsample n=50 000)

|                               |   spearman_vs_energia_kwh |
|:------------------------------|--------------------------:|
| energia_kwh_lag2              |                    0.9700 |
| energia_kwh_rolling_3         |                    0.9680 |
| energia_kwh_rolling_6         |                    0.9680 |
| energia_kwh_lag12             |                    0.9640 |
| energia_kwh_lag1              |                    0.9540 |
| energia_kwh_lag3              |                    0.9450 |
| clientes_facturados_lag2      |                    0.8700 |
| clientes_facturados_rolling_3 |                    0.8640 |
| clientes_facturados_lag1      |                    0.8540 |
| clientes_facturados_lag3      |                    0.8540 |
| mes                           |                   -0.0110 |
| anio                          |                   -0.0370 |
| tendencia                     |                   -0.0380 |

## 3. ¿La alta correlación de los lags implica leakage?

**No.** Los lags representan valores de la serie en meses anteriores al mes objetivo, no en el mismo mes. Una correlación alta entre `energia_kwh_lag1` y `energia_kwh` es la firma típica de una serie temporal con persistencia mes a mes: si una comuna factura 500 MWh en mayo, lo más probable es que facture algo parecido en junio.

El leakage operativo aparece cuando una feature usa información del **mismo mes t**, no cuando una feature rezagada correlaciona con el target. El reporte `reports/fase2_auditoria_leakage.md` documenta la verificación numérica de que ninguna feature contemporánea entra al modelo.

## 4. ¿Qué variables dominan antes del modelo?

Según la correlación Pearson con el target:

- Tres features con corr > 0.9: lags cortos del target y rolling de 3 meses.
- Persistencia anual (lag12) también con corr alta.
- Lags de `clientes_facturados` correlacionan moderadamente.
- Calendario (`anio`, `mes`) tienen correlación marginal porque la estacionalidad se captura mejor por `lag12`.

Esto es coherente con la importancia que después calcula ExtraTrees y queda documentado en `reports/fase2_modelo_final.md`.

## 5. EDA específico de Fase 2

- `reports/Imagenes/fase2_12_distribucion_target_log.png` — distribución log10 del target.
- `reports/Imagenes/fase2_13_lag1_vs_target.png` — scatter log-log lag1 vs target.
- `reports/Imagenes/fase2_14_lag12_vs_target.png` — scatter log-log lag12 vs target.
- `reports/Imagenes/fase2_10_heatmap_correlacion_pearson.png` — heatmap Pearson.
- `reports/Imagenes/fase2_11_heatmap_correlacion_spearman.png` — heatmap Spearman.
- `reports/Imagenes/fase2_15_resumen_leakage_features.png` — features permitidas vs excluidas.

## 6. Riesgos residuales declarados por el equipo

- **Duplicados de panel agregados**: la fuente original tenía una dimensión adicional no identificable; el equipo decidió sumar `energia_kwh` y `clientes_facturados` por panel y mes. Esta agregación se realiza al inicio del pipeline y queda documentada en `reports/fase2_features_temporales.md`.
- **Negativos en el target**: existen filas con `energia_kwh < 0` (correcciones / refacturaciones). El modelo aprende sobre ellos sin tratamiento especial; en producción podrían tratarse aparte.
- **Cobertura temporal por panel**: algunos paneles aparecen sólo en años recientes; el modelo aprende a partir del año en que el panel apareció (lag12 disponible).
- **Modelos opcionales no ejecutados**: XGBoost y LightGBM no estaban instalados al momento de la validación; el equipo lo declara abiertamente, no se simulan resultados.
