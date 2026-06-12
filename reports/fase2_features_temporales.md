# Fase 2 — Construcción de features temporales sin leakage

## 1. Origen

- Archivo de entrada: `data/interim/facturacion_clean.parquet`
- Filas originales: **490 753**
- Rango temporal: 2015-01-01 → 2024-12-01 (120 meses)
- Paneles únicos `(region, comuna, tipo_clientes, tarifa)`: **4 835**

## 2. Agregación de duplicados

- Filas tras agregar por `(fecha + panel key)`: **485 478**.
- Filas eliminadas por duplicidad: **5 275**.

La fuente original tiene una dimensión adicional no identificable (la clave panel no es única en 4 990 grupos).
Se decide **sumar `energia_kwh` y `clientes_facturados` por grupo** para conservar el total mensual por panel.
Esta agregación se realiza una sola vez, al inicio del pipeline, y queda registrada en este reporte.

## 3. Features creadas

| Columna | Descripción |
|---|---|
| `anio`, `mes` | Calendario directo. |
| `tendencia` | Meses desde el primer mes observado. |
| `region`, `comuna`, `tipo_clientes`, `tarifa` | Variables panel categóricas. |
| `energia_kwh_lag{1,2,3,12}` | Energía facturada en t-1, t-2, t-3 y t-12 (mismo mes año anterior). |
| `clientes_facturados_lag{1,2,3}` | Clientes facturados con rezago de 1, 2 y 3 meses. |
| `energia_kwh_rolling_{3,6}` | Media móvil de energía sobre **meses anteriores** (no incluye t). |
| `clientes_facturados_rolling_3` | Media móvil de clientes sobre los 3 meses previos. |

## 4. Eliminación de filas sin historial suficiente

- Filas antes de filtrar nulos por lag/rolling: **485 478**.
- Filas finales con historial completo: **428 396**.
- Filas descartadas: **57 082** (11.8 %).
- Rango temporal usable tras el descarte: **2016-01-01 → 2024-12-01**.

Los primeros 12 meses de cada panel quedan fuera por falta de `energia_kwh_lag12`. Es un costo aceptable: el dataset cubre 10 años, por lo que se conservan ~9 años efectivos de modelado por panel.

## 5. Decisión metodológica: sin información de mes t

En Presentación 1 el modelo usaba `clientes_facturados` del **mismo mes t** como feature. Esto producía un R² aparente de 0.97 apoyado en una relación casi contable entre energía y clientes.

Para Fase 2 el equipo decide eliminar toda variable contemporánea con el target:
- `clientes_facturados` del mes t **no se usa**.
- Sólo se permiten sus lags (1, 2, 3) y su media móvil de meses previos.
- Variables auxiliares SEN (demanda nacional, generación por fuente) **no se incluyen sin rezago**.

Esto reduce el R² esperado, pero deja un modelo que la distribuidora puede usar el día 1 del mes t.

## 6. Conexión con el feedback del profesor

- El feedback pidió corregir el leakage con lag 1 o lag 2. Aquí se incluyen lag 1, 2, 3 y 12 (estacionalidad anual).
- El feedback pidió que `clientes_facturados` no se siga usando contemporáneamente. Se excluye y se sustituye por sus rezagos.
- El feedback pidió validación temporal robusta. Esta etapa entrega el dataset listo para validación expanding-window en el siguiente script.

## 7. Salida

- Parquet: `data/processed/modelo_temporal.parquet`
- Filas: **428 396** × **19** columnas.
- Columnas: `fecha, anio, mes, tendencia, region, comuna, tipo_clientes, tarifa, energia_kwh_lag1, energia_kwh_lag2, energia_kwh_lag3, energia_kwh_lag12, clientes_facturados_lag1, clientes_facturados_lag2, clientes_facturados_lag3, energia_kwh_rolling_3, energia_kwh_rolling_6, clientes_facturados_rolling_3, energia_kwh`.
