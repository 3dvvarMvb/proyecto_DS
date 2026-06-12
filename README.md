# Predicción de energía eléctrica facturada en Chile

Proyecto de ciencia de datos para la predicción mensual de la energía eléctrica facturada a clientes regulados en Chile, desagregada por comuna, tipo de cliente y tarifa.

## Pregunta de investigación

¿Es posible predecir la energía total mensual facturada (kWh) por combinación de comuna, tipo de cliente y tarifa, utilizando datos históricos de facturación y contexto del sistema eléctrico nacional?

## Tipo de problema

Aprendizaje supervisado — regresión sobre panel temporal. El dataset corresponde a series de tiempo mensuales múltiples indexadas por unidad geográfica y tarifaria.

## Estructura del repositorio

```
proyecto_DS/
├── README.md
├── requirements.txt
├── data/
│   ├── raw/                   # Datasets originales (sin modificar)
│   └── README.md              # Fuentes y descripción de archivos raw
├── notebooks/
│   ├── analisis_reproducible.ipynb        # Presentación 1
│   └── analisis_final_reproducible.ipynb  # Presentación 2 (Fase 2)
├── docs/                      # Informe escrito (PDF u otros documentos)
├── models/                    # Modelo final serializado (joblib)
├── src/
│   ├── 01_inventario_datasets.py
│   ├── 02_limpieza_facturacion.py
│   ├── 03_analisis_exploratorio.py
│   ├── 04_preparar_datasets_modelado.py
│   ├── 05_integrar_auxiliares.py
│   ├── 06_auditoria_datos.py
│   ├── 07_graficos_presentacion.py
│   ├── 08_modelo_energia.py
│   ├── 09_seleccion_modelo_correlacion.py
│   ├── 10_features_temporales.py            # Fase 2
│   ├── 11_validacion_modelos.py             # Fase 2
│   ├── 12_modelo_final.py                   # Fase 2
│   └── 13_interpretacion_modelo.py          # Fase 2
└── reports/
    ├── auditoria_datos.md
    ├── calidad_target_energia.md
    ├── auditoria_modelo.md
    ├── seleccion_modelo_y_correlacion.md
    ├── resumen_analisis_exploratorio.md
    ├── resumen_modelo_energia.md
    ├── guion_presentacion.md
    ├── fase2_cliente_objetivo.md             # Fase 2
    ├── fase2_features_temporales.md          # Fase 2
    ├── fase2_validacion_modelos.md           # Fase 2
    ├── fase2_modelo_final.md                 # Fase 2
    ├── fase2_interpretacion_resultados.md    # Fase 2
    ├── fase2_guion_presentacion.md           # Fase 2
    └── Imagenes/                             # Figuras (presentación 1 + fase 2)
```

## Reproducción del pipeline

Los scripts deben ejecutarse en orden desde la raíz del repositorio. Los archivos intermedios y procesados se generan localmente y están excluidos del control de versiones (`.gitignore`).

```bash
python src/01_inventario_datasets.py             # inventario de archivos raw
python src/02_limpieza_facturacion.py            # → data/interim/facturacion_clean.parquet
python src/03_analisis_exploratorio.py           # EDA básico
python src/04_preparar_datasets_modelado.py      # → data/processed/modeling_*.parquet
python src/05_integrar_auxiliares.py             # → data/processed/modeling_con_auxiliares.parquet
python src/06_auditoria_datos.py                 # → reports/auditoria_datos.md
python src/07_graficos_presentacion.py           # → reports/Imagenes/ (01–07)
python src/08_modelo_energia.py                  # → reports/resumen_modelo_energia.md
python src/09_seleccion_modelo_correlacion.py    # → reports/Imagenes/ (08–16)
```

El notebook `notebooks/analisis_reproducible.ipynb` replica las conclusiones principales de la Presentación 1 en un único archivo ejecutable.

## Fase 2 — Modelo final orientado a distribuidoras eléctricas

Tras el feedback de Presentación 1, el equipo reformula el problema con un cliente concreto y corrige el leakage operativo. La etapa completa de Fase 2 vive en los scripts 10–13 y los reportes `reports/fase2_*.md`.

**Cliente objetivo:** distribuidoras eléctricas chilenas (Enel, CGE, Saesa, Frontel, Chilectra Río Maipo).

**Problema de negocio:** estimar la energía mensual facturada por panel `(comuna, tipo_clientes, tarifa)` antes del cierre del mes, para validar la proyección de ingresos, detectar desvíos y priorizar campañas comerciales.

**Corrección de leakage:** `clientes_facturados` del mes t **deja de usarse** como feature. Se reemplaza por sus rezagos (`_lag1`, `_lag2`, `_lag3`) y por lags del target (`energia_kwh_lag1`, `_lag2`, `_lag3`, `_lag12`) más rolling means de meses previos.

**Validación:** expanding-window de 3 folds (val 2022, val 2023, val 2024) — el fold 3 actúa también como test final.

**Cómo ejecutar la fase 2:**

```bash
python src/10_features_temporales.py          # → data/processed/modelo_temporal.parquet
python src/11_validacion_modelos.py           # → reports/fase2_validacion_modelos.md
python src/12_modelo_final.py                 # → models/modelo_final.joblib, reports/fase2_modelo_final.md
python src/13_interpretacion_modelo.py        # → reports/fase2_interpretacion_resultados.md
```

El notebook `notebooks/analisis_final_reproducible.ipynb` replica las conclusiones de la Fase 2.

### Resultados Fase 2 (test 2024, modelo final)

| Modelo | MAE (kWh) | RMSE (kWh) | R² | WAPE |
|---|---:|---:|---:|---:|
| ExtraTrees(n=80, d=12) | 66 019 | 342 397 | 0.9768 | 12.4 % |
| Persistencia (lag1)    | — | 367 930 | — | 14.7 % |
| Dummy (media)          | — | 2 247 736 | ≈ 0 | 150 % |

**Mejoras frente a Presentación 1:**

- Sin información del mes t → modelo operativo, no contable.
- Validación expanding-window con 3 folds en lugar de holdout único.
- Métrica WAPE alineada con el criterio de la distribuidora.
- Diagnóstico explícito de overfitting (gap R² train−test) y underfitting (R²_train).
- Interpretación por región, tipo de cliente y mes para guiar decisiones operativas.

## Dependencias

Ver `requirements.txt`. Instalación:

```bash
pip install -r requirements.txt
```

## Resultados principales (Presentación 1)

| Modelo | MAE (kWh) | RMSE (kWh) | R² |
|---|---:|---:|---:|
| RandomForest (n=100, d=10) | 127 376 | 392 873 | 0.9699 |
| DecisionTree (d=10) | 138 622 | 452 808 | 0.9601 |
| Ridge (α=1) | 331 047 | 765 307 | 0.8860 |
| DummyRegressor (media) | 804 823 | 2 266 224 | ≈ 0.00 |

Validación: holdout temporal 80/20 por fecha única (train 2018-04 → 2023-07, test 2023-08 → 2024-12). Sin tuning de hiperparámetros.

La variable `clientes_facturados` explica la mayor parte del R² (importancia ≈ 0.89 en el RandomForest). Sin ella el R² baja de 0.97 a 0.80. Esto se analiza en detalle en `reports/auditoria_modelo.md`.

## Limitaciones declaradas

- `clientes_facturados` es casi contemporánea con el target; para predicción de meses futuros debería usarse su lag.
- Los auxiliares SEN (demanda y generación nacional) son agregados por mes y no aportan varianza a nivel de comuna.
- La clave panel `(fecha, region, comuna, tipo_clientes, tarifa)` no es única en el dataset original (5 275 filas en 4 990 grupos); la dimensión faltante no fue identificada.

## Autores

Proyecto de la asignatura de Inteligencia de Negocios / Ciencia de Datos.
Repositorio preparado para entrega académica del proyecto de Data Science.
