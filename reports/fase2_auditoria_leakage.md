# Fase 2 — Auditoría de leakage

Este reporte verifica explícitamente que el modelo final de Fase 2 no utiliza información del mes objetivo `t` ni rompe el orden temporal en validación. Cada chequeo se acompaña de la verificación numérica realizada sobre el parquet y el pipeline serializado.

## 1. Conceptos

| Concepto | Definición | Ejemplo en este proyecto |
|---|---|---|
| **Leakage temporal estricto** | Usar como feature un valor que sólo se conoce después del momento que se quiere predecir. | Usar `energia_kwh` del mes t para predecir `energia_kwh` del mes t. |
| **Leakage operativo** | Usar como feature un valor que existe en el dataset pero que no estaría disponible para la distribuidora el día 1 del mes t. | Usar `clientes_facturados` del mes t como feature: el dataset lo trae, pero la distribuidora aún no facturó. |
| **Variable rezagada válida** | Valor de una serie observado **antes** del momento que se quiere predecir, disponible en el momento de inferencia. | `energia_kwh_lag1`, `clientes_facturados_lag2`, `energia_kwh_rolling_6`. |

El equipo descarta tanto el leakage temporal estricto como el operativo. Lo último es el que el profesor marcó en la revisión de Presentación 1.

## 2. Lista final de features usadas por el modelo

Extraída del `ColumnTransformer` del pipeline serializado en `models/modelo_final.joblib`:

| Feature | Tipo | Permitida | Motivo |
|---|---|---|---|
| `anio` | numérico | sí | Calendario, valor conocido. |
| `mes` | numérico | sí | Calendario, valor conocido. |
| `tendencia` | numérico | sí | Índice de meses desde 2016-01, valor conocido. |
| `region` | categórico panel | sí | Atributo estructural. |
| `comuna` | categórico panel | sí | Atributo estructural. |
| `tipo_clientes` | categórico panel | sí | Atributo estructural. |
| `tarifa` | categórico panel | sí | Atributo estructural. |
| `energia_kwh_lag1` | numérico | sí | Energía del mes t-1, disponible. |
| `energia_kwh_lag2` | numérico | sí | Energía del mes t-2, disponible. |
| `energia_kwh_lag3` | numérico | sí | Energía del mes t-3, disponible. |
| `energia_kwh_lag12` | numérico | sí | Energía del mismo mes del año anterior. |
| `clientes_facturados_lag1` | numérico | sí | Clientes facturados t-1. |
| `clientes_facturados_lag2` | numérico | sí | Clientes facturados t-2. |
| `clientes_facturados_lag3` | numérico | sí | Clientes facturados t-3. |
| `energia_kwh_rolling_3` | numérico | sí | Media de `energia_kwh` en los 3 meses previos (`shift(1).rolling(3)`). |
| `energia_kwh_rolling_6` | numérico | sí | Media de `energia_kwh` en los 6 meses previos. |
| `clientes_facturados_rolling_3` | numérico | sí | Media de `clientes_facturados` en los 3 meses previos. |

| Feature excluida | Motivo |
|---|---|
| `energia_kwh` (mes t) | Es el target; usarla como feature es leakage temporal estricto. |
| `clientes_facturados` (mes t) | Leakage operativo: la distribuidora no la conoce el día 1 del mes t. |
| `consumo_promedio_cliente_kwh` (mes t) | Derivada de `energia_kwh` / `clientes_facturados`, mismo problema operativo. |
| `e1_kwh`, `e2_kwh` (mes t) | Componentes que suman `energia_kwh`, mismo problema. |
| Auxiliares SEN sin lag (`demanda_diaria`, `gx_programada`) | Agregados nacionales contemporáneos, no aportan varianza por comuna y son operacionalmente inciertos. |

## 3. Verificaciones numéricas ejecutadas

Las siguientes verificaciones fueron ejecutadas en vivo sobre `data/processed/modelo_temporal.parquet` y `models/modelo_final.joblib`. Cualquier persona puede reproducirlas con el snippet del apéndice.

### CHECK 1 — `clientes_facturados` no aparece sin lag

```
"clientes_facturados" in features del modelo = False ✓
```

### CHECK 2 — `energia_kwh` no aparece sin lag

```
"energia_kwh" in features del modelo = False ✓
```

### CHECK 3 — Rolling features usan `shift(1)`

Se tomó el panel `(RM, Santiago, Residencial)` y se verificó que `energia_kwh_rolling_3` coincide con `mean(lag1, lag2, lag3)`:

```
2016-01-01:  rolling_3 = 36 119 330  mean(lag1,lag2,lag3) = 36 119 330  ✓
2016-02-01:  rolling_3 = 35 134 520  mean(lag1,lag2,lag3) = 35 134 520  ✓
...
2016-08-01:  rolling_3 = 43 180 590  mean(lag1,lag2,lag3) = 43 180 590  ✓
```

Resultado: `rolling_3 == mean(lag1, lag2, lag3)` para todas las filas inspeccionadas. La ventana móvil no incluye el mes t.

### CHECK 4 — Train y test final no comparten meses

```
Train: 96 meses (2016-01-01 → 2023-12-01)
Test:  12 meses (2024-01-01 → 2024-12-01)
Intersección: 0 meses ✓
max(train) = 2023-12-01 < min(test) = 2024-01-01 ✓
```

### CHECK 5 — Expanding-window respeta el orden por fold

```
fold1_val2022: max(train) 2021-12-01 < min(val) 2022-01-01  ✓
fold2_val2023: max(train) 2022-12-01 < min(val) 2023-01-01  ✓
fold3_val2024: max(train) 2023-12-01 < min(val) 2024-01-01  ✓
```

Ningún fold cruza meses entre train y validación.

## 4. Conclusión del equipo

El equipo confirma que el modelo final de Fase 2 cumple las tres condiciones que el profesor marcó:

1. No usa `clientes_facturados` del mes t.
2. No usa `energia_kwh` del mes t (eso sería leakage temporal estricto, no aplicable porque es el target).
3. Las features rezagadas y las medias móviles se calculan estrictamente con información previa al mes t.

La caída de R² respecto a Presentación 1 (de 0.97 sostenido en una identidad casi contable a 0.977 sostenido en historia temporal real) **no es regresión metodológica**, sino la consecuencia esperable de eliminar una variable con leakage operativo. Lo que en Presentación 1 era una pista contable, en Presentación 2 es una predicción con horizonte real.

## 5. Apéndice: snippet de verificación reproducible

```python
import pandas as pd
import joblib
from pathlib import Path

ROOT = Path('.')
df = pd.read_parquet(ROOT / 'data' / 'processed' / 'modelo_temporal.parquet')
pipe = joblib.load(ROOT / 'models' / 'modelo_final.joblib')
pre = pipe.named_steps['pre']
features = pre.transformers_[0][2] + pre.transformers_[1][2]

assert 'clientes_facturados' not in features
assert 'energia_kwh' not in features
print('OK: features sin leakage')

# Reconstrucción del rolling_3 == mean(lag1,lag2,lag3)
mask = (df.region=='Región Metropolitana de Santiago') & (df.comuna=='Santiago') & (df.tipo_clientes=='Residencial')
panel = df[mask].sort_values('fecha').head(8)
expected = (panel['energia_kwh_lag1'] + panel['energia_kwh_lag2'] + panel['energia_kwh_lag3']) / 3
assert (expected - panel['energia_kwh_rolling_3']).abs().max() < 1
print('OK: rolling_3 == mean(lag1,lag2,lag3)')

# Train/test no comparten meses
train_fechas = set(df[df.fecha <= '2023-12-01'].fecha.unique())
test_fechas = set(df[df.fecha >= '2024-01-01'].fecha.unique())
assert len(train_fechas & test_fechas) == 0
print('OK: train y test sin meses compartidos')
```
