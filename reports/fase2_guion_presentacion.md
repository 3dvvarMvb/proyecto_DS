# Guion Presentación 2 — Modelo final orientado a distribuidoras eléctricas

17 slides. Duración objetivo: 18–22 minutos.

---

## Slide 1 — Portada

**Título:** Predicción mensual de energía facturada para una distribuidora eléctrica chilena — Presentación 2.

**Contenido:** título, integrantes, ramo, fecha.

**Gráfico:** ninguno.

**Lo que dice el expositor:** "En presentación 1 cometimos un error metodológico. Hoy mostramos cómo lo corregimos y por qué el modelo resultante sirve para una distribuidora."

---

## Slide 2 — Feedback recibido en Presentación 1

**Contenido:**

- Definir para quién es el modelo.
- El cliente objetivo debe guiar las decisiones.
- Las conclusiones no deben parecer generadas por IA.
- Corregir leakage con lag 1 o lag 2.
- No usar `clientes_facturados` del mismo mes.
- Cuidar underfitting y overfitting.
- Validación robusta e interpretación de resultados.

**Gráfico:** tabla resumen del feedback con "qué se hizo al respecto" al lado.

**Lo que dice el expositor:** "El profesor nos pidió siete correcciones concretas. Cada una está atendida en esta presentación, no solo declarada."

---

## Slide 3 — Cliente objetivo

**Contenido:**

- Distribuidoras eléctricas: Enel Distribución, CGE, Saesa, Frontel, Chilectra Río Maipo.
- Por qué no generadoras: su decisión clave es el despacho horario, no la facturación mensual.
- Por qué no transmisoras: cobran tarifa regulada, no facturan energía a cliente final.

**Gráfico:** mapa estilizado con la cadena generación → transmisión → distribución → cliente final, destacando que el target del modelo es la última etapa.

**Lo que dice el expositor:** "Elegimos distribuidora porque el dataset reporta facturación de clientes regulados. Coincide con lo que vende una distribuidora y con sus decisiones operativas."

---

## Slide 4 — Problema de negocio

**Contenido:** la distribuidora necesita saber cuánta energía facturará el mes siguiente por comuna, tipo de cliente y tarifa, para validar la proyección mensual de ingresos, comparar con la energía comprada y detectar desvíos antes del cierre.

**Gráfico:** diagrama de flujo: dato histórico → modelo → pronóstico → 3 decisiones internas (planificación comercial, gestión de demanda, análisis de clientes).

**Lo que dice el expositor:** "El modelo apoya tres decisiones concretas dentro de la distribuidora. No es predicción de demanda horaria ni despacho, es proyección contable mensual."

---

## Slide 5 — Reformulación técnica

**Contenido:**

- Target: `energia_kwh` mensual.
- Panel: `(region, comuna, tipo_clientes, tarifa)`.
- Horizonte: t+1 mes.
- Métrica: WAPE (no MAPE, no accuracy).
- Criterio de éxito: WAPE ≤ 15 % y mejora ≥ 20 % de RMSE sobre persistencia.

**Gráfico:** tabla 5×2 con las decisiones del equipo.

**Lo que dice el expositor:** "WAPE es robusto a paneles con energía baja, no requiere y_true>0 estricto y se interpreta directamente como porcentaje del kWh total."

---

## Slide 6 — Corrección de leakage

**Contenido:**

- En presentación 1, `clientes_facturados` del mes t explicaba 89 % de la importancia.
- No era leakage temporal estricto, pero sí leakage operativo: la distribuidora no conoce ese valor el día 1 del mes.
- Decisión: la columna no entra al pipeline. Se permiten sus rezagos (lag 1, 2, 3).

**Gráfico recomendado:** [`reports/Imagenes/fase2_06_importancia_variables.png`](Imagenes/fase2_06_importancia_variables.png) — la importancia del modelo final con `clientes_facturados` ya fuera; mostrar lado a lado con la importancia de Presentación 1 si el espacio lo permite.

**Lo que dice el expositor:** "Si el modelo necesita una variable que la distribuidora aún no tiene, no sirve. La sacamos y el R² bajó como se esperaba; eso es honesto."

---

## Slide 7 — Features temporales construidas

**Contenido:**

- Calendario: `anio`, `mes`, `tendencia`.
- Categóricas panel: `region`, `comuna`, `tipo_clientes`, `tarifa`.
- Lags target: `energia_kwh_lag1`, `_lag2`, `_lag3`, `_lag12`.
- Lags compañía: `clientes_facturados_lag1`, `_lag2`, `_lag3`.
- Rolling medio: `energia_kwh_rolling_3`, `_rolling_6`, `clientes_facturados_rolling_3`.

**Gráfico:** tabla de features con columna "qué captura" (persistencia, estacionalidad, tendencia, dinámica reciente).

**Lo que dice el expositor:** "Doce meses se descartan por falta de historial para lag 12. Queda un dataset de 428 396 filas, 108 meses por panel, 17 features de entrada."

---

## Slide 8 — Validación temporal expanding-window

**Contenido:** 3 folds:

- Fold 1: train ≤ 2021-12 → val 2022.
- Fold 2: train ≤ 2022-12 → val 2023.
- Fold 3: train ≤ 2023-12 → val 2024.

**Gráfico:** barra de tiempo con los 3 folds apilados, indicando train y val por color.

**Lo que dice el expositor:** "El fold 3 también funciona como test final porque es la ventana más cercana al uso real."

---

## Slide 9 — Comparación de modelos

**Contenido:** tabla con 6 modelos: Dummy, LinearRegression, Ridge, RandomForest(80,12), ExtraTrees(80,12), HistGB(0.1, 200). Columnas: R²_train, R²_test, WAPE_test promedio, R²_gap.

**Gráfico recomendado:** [`reports/Imagenes/fase2_01_comparacion_modelos.png`](Imagenes/fase2_01_comparacion_modelos.png) — barras horizontales con R², WAPE y RMSE.

**Lo que dice el expositor:** "Cinco modelos no-baseline llegan a R² > 0.93. La diferencia entre ellos es de centésimas. El criterio de desempate es WAPE y consistencia entre folds."

---

## Slide 10 — Diagnóstico overfitting y underfitting

**Contenido:**

- Underfitting: R²_train < 0.5 → solo Dummy aplica.
- Overfitting: R²_train − R²_test > 0.10 → ninguno cae en esta categoría.
- Los modelos no-lineales tienen gap entre 0.01 y 0.05; los lineales tienen gap negativo (val ligeramente mejor que train), lo que indica que no hay sobreajuste y el modelo lineal no captura toda la señal.

**Gráfico recomendado:** [`reports/Imagenes/fase2_02_train_vs_test.png`](Imagenes/fase2_02_train_vs_test.png) — pares de barras train/test por modelo.

**Lo que dice el expositor:** "No nos quedamos con el modelo de mayor R². Nos quedamos con el de menor WAPE consistente entre folds y con gap controlado."

---

## Slide 11 — Selección del modelo final

**Contenido:** ExtraTreesRegressor(n=80, max_depth=12, random_state=42), `OrdinalEncoder` para categóricas. WAPE_test promedio 0.139, gap R² ≈ 0.026.

**Gráfico recomendado:** [`reports/Imagenes/fase2_03_error_por_fold.png`](Imagenes/fase2_03_error_por_fold.png) — WAPE por fold y por modelo.

**Lo que dice el expositor:** "ExtraTrees ganó por consistencia. Tiene menor WAPE en los tres folds y tiempo de entrenamiento razonable."

---

## Slide 12 — Resultados del modelo final (test 2024)

**Contenido:**

- MAE: 66 019 kWh.
- RMSE: 342 397 kWh.
- R²: 0.977.
- WAPE: 12.4 %.

**Comparación con baselines:**

- Dummy: WAPE 150 %, RMSE 2.25 M.
- Persistencia (lag1): WAPE 14.7 %, RMSE 367 930.
- ExtraTrees: WAPE 12.4 %, RMSE 342 397. Mejora 6.9 % vs persistencia.

**Gráfico recomendado:** [`reports/Imagenes/fase2_04_real_vs_predicho.png`](Imagenes/fase2_04_real_vs_predicho.png) — scatter log-log de pares reales vs predichos.

**Lo que dice el expositor:** "Cumplimos WAPE ≤ 15 %. La mejora vs persistencia es menor que el 20 % que pusimos como meta; lo declaramos abiertamente y lo discutimos en el slide de limitaciones."

---

## Slide 13 — Interpretación: importancia de variables

**Contenido:** top 6 features por importancia: `energia_kwh_rolling_6` (0.229), `energia_kwh_lag1` (0.164), `energia_kwh_rolling_3` (0.144), `energia_kwh_lag12` (0.133), `energia_kwh_lag3` (0.110), `energia_kwh_lag2` (0.097). Las features categóricas (region, comuna, tarifa) suman menos del 0.3 % combinadas.

**Gráfico recomendado:** [`reports/Imagenes/fase2_06_importancia_variables.png`](Imagenes/fase2_06_importancia_variables.png).

**Lo que dice el expositor:** "Las variables más influyentes son históricos de energía: rolling de 6 meses, lag1, rolling de 3 meses y lag12. El equipo interpreta esto como evidencia de persistencia reciente y estacionalidad anual, sin depender de `clientes_facturados` del mismo mes. Ninguna variable concentra más del 25 % de la decisión, lo que reparte el riesgo entre múltiples señales históricas."

---

## Slide 14 — Conexión con la distribuidora: error por segmento

**Contenido:**

- Mejor región: Antofagasta (WAPE 6.8 %).
- Peor región: La Araucanía (WAPE 23.0 %).
- Residencial generalmente más predecible que no residencial.

**Gráficos recomendados:**

- [`reports/Imagenes/fase2_07_error_por_region.png`](Imagenes/fase2_07_error_por_region.png)
- [`reports/Imagenes/fase2_08_error_por_tipo_cliente.png`](Imagenes/fase2_08_error_por_tipo_cliente.png)

**Lo que dice el expositor:** "Para la distribuidora esta tabla vale más que el R² global. Le dice exactamente en qué regiones puede confiar el pronóstico y en cuáles debe complementarlo con revisión manual."

---

## Slide 15 — Limitaciones declaradas

**Contenido:**

- Horizonte t+1: para horizontes mayores se requiere predicción recursiva (acumulación de error).
- ExtraTrees no entrega intervalos de confianza nativos.
- Mejora marginal sobre persistencia (~7 %): el dataset tiene paneles muy persistentes; el modelo gana en regiones específicas.
- Auxiliares SEN no incluidos: son agregados nacionales sin varianza por comuna.
- Duplicados de panel agregados (5 000 grupos): la dimensión faltante de la fuente no se identifica.

**Gráfico:** ninguno.

**Lo que dice el expositor:** "Esta es la sección más importante. Decir hasta dónde llega un modelo es parte del trabajo. Si lo escondemos, el área comercial se va a frustrar cuando la realidad no calce."

---

## Slide 16 — Trabajo futuro

**Contenido:**

- Predicción multi-step recursiva con bootstrap para intervalos.
- Incorporar variables exógenas con lag (clima, COVID, festivos).
- Modelos por segmento (uno por región o por tipo de cliente).
- Pasar a producción con un job mensual que entregue el pronóstico al ERP.

**Gráfico:** roadmap visual.

**Lo que dice el expositor:** "Hay tres líneas claras de mejora. La más útil para la distribuidora es probablemente la de intervalos de confianza, porque cambia un número en un rango operativo."

---

## Slide 17 — Conclusión

**Contenido:** decisiones del equipo:

1. Reformulamos el problema con la distribuidora como cliente concreto.
2. Eliminamos `clientes_facturados` del mes t como feature.
3. Construimos features temporales con lags 1, 2, 3, 12 y rolling 3, 6.
4. Validamos con expanding-window de 3 folds.
5. Seleccionamos por WAPE consistente, no por R² máximo.
6. Reportamos el modelo final, sus limitaciones y dónde sirve a la distribuidora.

**Gráfico:** una sola figura recap — la comparación R² vs WAPE de presentación 1 y presentación 2 lado a lado.

**Lo que dice el expositor:** "Presentación 1 tenía 0.97 de R² apoyado en una identidad casi contable. Presentación 2 tiene 0.977 de R² sostenido en historia temporal real. Es el mismo número, pero la primera versión no era defendible. La segunda sí."

---

## Slide A0 — Auditoría de leakage y correlación (apéndice expuesto si hay tiempo)

**Título:** Auditoría de leakage y correlación.

**Contenido:**

- Heatmap de correlaciones Pearson sobre features numéricas y target.
- Tabla resumen de features permitidas vs excluidas del modelo.
- Confirmación numérica: la rolling mean usa `shift(1)`, y train/test no comparten meses.

**Gráficos recomendados:**

- [`reports/Imagenes/fase2_10_heatmap_correlacion_pearson.png`](Imagenes/fase2_10_heatmap_correlacion_pearson.png)
- [`reports/Imagenes/fase2_15_resumen_leakage_features.png`](Imagenes/fase2_15_resumen_leakage_features.png)

**Lo que dice el expositor:** "La alta correlación entre `energia_kwh_lag1` y `energia_kwh` no es leakage: es la firma de una serie temporal con persistencia. Una variable rezagada es válida porque la distribuidora la conoce antes del mes objetivo. La verificación numérica está en `reports/fase2_auditoria_leakage.md` y `reports/fase2_auditoria_final.md`."

---

## Apéndice (slides de respaldo, no se exponen por defecto)

- A1 — Diagrama del pipeline completo (`src/02 → 10 → 11 → 12 → 13 → 14`).
- A2 — Tabla completa de validación por fold (`reports/fase2_validacion_resultados.csv`).
- A3 — Residuos del modelo final ([`reports/Imagenes/fase2_05_residuos.png`](Imagenes/fase2_05_residuos.png)).
- A4 — Notebook reproducible ([`notebooks/analisis_final_reproducible.ipynb`](../notebooks/analisis_final_reproducible.ipynb)).
- A5 — Reporte de interpretación (`reports/fase2_interpretacion_resultados.md`).
- A6 — Heatmap Spearman ([`reports/Imagenes/fase2_11_heatmap_correlacion_spearman.png`](Imagenes/fase2_11_heatmap_correlacion_spearman.png)).
- A7 — Distribución log del target ([`reports/Imagenes/fase2_12_distribucion_target_log.png`](Imagenes/fase2_12_distribucion_target_log.png)).
- A8 — Lag1 vs target ([`reports/Imagenes/fase2_13_lag1_vs_target.png`](Imagenes/fase2_13_lag1_vs_target.png)) y Lag12 vs target ([`reports/Imagenes/fase2_14_lag12_vs_target.png`](Imagenes/fase2_14_lag12_vs_target.png)).
- A9 — Auditoría de leakage detallada (`reports/fase2_auditoria_leakage.md`).
- A10 — Auditoría final del dataset (`reports/fase2_auditoria_final.md`).
