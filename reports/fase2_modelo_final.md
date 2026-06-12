# Fase 2 — Modelo final

## 1. Modelo seleccionado

**`ExtraTreesRegressor(n_estimators=80, max_depth=12, random_state=42)`**.

El equipo lo elige porque obtuvo el **menor WAPE promedio** entre los 6 modelos comparados en la validación expanding-window de 3 folds. Además presenta un gap train−test razonable (≤ 0.05 R²) y tiempos de fit aceptables (~10–15 s por fold).

La preferencia por menor WAPE (no por mayor R²) refleja el criterio de negocio: la distribuidora prioriza error relativo bajo sobre el agregado kWh, no captura de varianza global.

## 2. Split de entrenamiento y test final

- Train: **378,184** filas, 2016-01-01 → 2023-12-01 (8 años completos tras lag12).
- Test: **50,212** filas, 2024-01 → 2024-12 (12 meses, ventana operativa relevante).

El split es **estrictamente temporal** y coincide con el fold 3 de la validación expanding-window. Es el horizonte más cercano al uso real de la distribuidora.

## 3. Métricas finales

| Métrica   |        Train |    Test 2024 |
|:----------|-------------:|-------------:|
| MAE       |  49,863.1082 |  66,019.1047 |
| RMSE      | 211,926.5065 | 342,397.1627 |
| R²        |       0.9915 |       0.9768 |
| WAPE      |       0.0925 |       0.1239 |
| sMAPE     |       0.4321 |       0.4462 |

### Comparación con baselines

| Modelo                 |     MAE_test |      RMSE_test |   WAPE_test |   R2_test |
|:-----------------------|-------------:|---------------:|------------:|----------:|
| Dummy (media de train) | 800,774.0134 | 2,247,735.8401 |      1.5025 |   -0.0000 |
| Persistencia (lag1)    |  78,528.2459 |   367,929.6621 |      0.1473 |    0.9732 |
| ExtraTrees final       |  66,019.1047 |   342,397.1627 |      0.1239 |    0.9768 |

El modelo final reduce el RMSE en **6.9 %** respecto a la persistencia simple (lag1) y el WAPE en **15.9 %**. El criterio de negocio (mejora ≥20 % de RMSE sobre persistencia) no se cumple.

## 4. Justificación técnica

- **ExtraTrees** captura no linealidades entre el panel categórico y los lags del target sin requerir OHE de alta cardinalidad (`OrdinalEncoder` mantiene la dimensión en 17 columnas).
- Con `max_depth=12` evita memorizar el train (gap R² ≈ 0.015 en fold 3) y mantiene capacidad suficiente para diferenciar paneles.
- 80 árboles es suficiente: subir a 200 mejora marginalmente las métricas y triplica el tiempo de fit.
- La predicción para 2024 usa información disponible **antes del primer día del mes t**: lags 1–12, rolling means de meses previos, y atributos panel. No usa `clientes_facturados` del mes t.

## 5. Justificación de negocio

Para la distribuidora, los criterios operativos eran (ver `reports/fase2_cliente_objetivo.md`):

1. **WAPE ≤ 15 %** → resultado: 12.4 % (cumple).
2. **Mejora ≥ 20 % RMSE sobre persistencia** → 6.9 % (no cumple).
3. **Sin información del mes t** → cumple por construcción (ver feature list).
4. **Interpretabilidad** → la importancia de variables muestra el aporte relativo de los lags, lo que permite explicar al área comercial qué factor histórico domina cada zona.

## 6. Por qué el modelo ya no depende de `clientes_facturados` del mes `t`

En Presentación 1 la importancia de `clientes_facturados` (mes t) era de 0.89 — el modelo era esencialmente una función contable. En Presentación 2 la columna no entra al pipeline.

Top 10 features por importancia en el modelo final:

| feature                       |   importance |
|:------------------------------|-------------:|
| energia_kwh_rolling_6         |       0.2287 |
| energia_kwh_lag1              |       0.1640 |
| energia_kwh_rolling_3         |       0.1440 |
| energia_kwh_lag12             |       0.1333 |
| energia_kwh_lag3              |       0.1098 |
| energia_kwh_lag2              |       0.0967 |
| clientes_facturados_rolling_3 |       0.0452 |
| clientes_facturados_lag1      |       0.0272 |
| clientes_facturados_lag3      |       0.0263 |
| clientes_facturados_lag2      |       0.0136 |

Las variables más influyentes son históricos de energía: `energia_kwh_rolling_6`, `energia_kwh_lag1`, `energia_kwh_rolling_3` y `energia_kwh_lag12`. El equipo interpreta esto como evidencia de persistencia reciente y estacionalidad anual, sin depender de `clientes_facturados` del mismo mes. Toda esa información está disponible para la distribuidora el día 1 del mes t.

## 7. Figuras

- `reports/Imagenes/fase2_04_real_vs_predicho.png` — log-log de pares reales vs predichos.
- `reports/Imagenes/fase2_05_residuos.png` — histograma de residuos y residuos vs predicción.
- `reports/Imagenes/fase2_06_importancia_variables.png` — top 15 features.

## 8. Limitaciones declaradas por el equipo

- El horizonte de pronóstico es **t+1 (un mes)**. Para horizontes mayores hay que recursivar el modelo (predecir t+1, luego usar esa predicción como input para t+2), lo cual amplifica el error.
- El dataset agrega duplicados sobre la clave panel (~5 000 grupos). Esta decisión preserva el total kWh pero oculta la dimensión faltante de la fuente.
- El test 2024 incluye los primeros meses de 2024 que el modelo aprende parcialmente vía rolling de 2023; sin embargo no hay leakage estricto porque rolling se calcula con shift(1).
- ExtraTrees no provee intervalos de confianza nativos; para la distribuidora podría sumarse bootstrap o quantile regression como mejora futura.
