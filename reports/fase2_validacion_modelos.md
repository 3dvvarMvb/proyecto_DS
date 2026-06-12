# Fase 2 — Validación temporal y comparación de modelos

## 1. Estrategia de validación

Validación temporal **expanding-window** con 3 folds. En cada fold, el conjunto de entrenamiento acumula meses anteriores y el conjunto de validación es el año siguiente completo.

| fold          | train_hasta   | val_desde   | val_hasta   |
|:--------------|:--------------|:------------|:------------|
| fold1_val2022 | 2021-12-01    | 2022-01-01  | 2022-12-01  |
| fold2_val2023 | 2022-12-01    | 2023-01-01  | 2023-12-01  |
| fold3_val2024 | 2023-12-01    | 2024-01-01  | 2024-12-01  |

Esta estrategia respeta el orden temporal y nunca usa meses futuros para entrenar. El fold 3 (`val2024`) actúa también como **test final** porque es la ventana más cercana al horizonte operativo de la distribuidora.

## 2. Modelos comparados

| modelo                  | familia   |
|:------------------------|:----------|
| Dummy(media)            | baseline  |
| LinearRegression        | lineal    |
| Ridge(alpha=1)          | lineal    |
| RandomForest(n=80,d=12) | arbol     |
| ExtraTrees(n=80,d=12)   | arbol     |
| HistGB(lr=0.1,iter=200) | boost     |

Modelos opcionales no instalados (no se ejecutaron): XGBoost, LightGBM.

## 3. Resultados por fold

| fold          | modelo                  |   R2_train |   R2_test |      RMSE_test |     MAE_test |   WAPE_test |   sMAPE_test |   R2_gap |   fit_s |
|:--------------|:------------------------|-----------:|----------:|---------------:|-------------:|------------:|-------------:|---------:|--------:|
| fold1_val2022 | Dummy(media)            |     0.0000 |   -0.0015 | 2,180,185.5638 | 820,397.8637 |      1.6151 |       1.5579 |   0.0015 |  0.0000 |
| fold1_val2022 | LinearRegression        |     0.9587 |    0.9762 |   336,243.7121 |  76,959.4097 |      0.1515 |       0.9070 |  -0.0174 |  1.2000 |
| fold1_val2022 | Ridge(alpha=1)          |     0.9587 |    0.9762 |   336,270.0281 |  75,827.6373 |      0.1493 |       0.8760 |  -0.0174 |  0.8000 |
| fold1_val2022 | RandomForest(n=80,d=12) |     0.9926 |    0.9741 |   350,900.1440 |  63,585.1898 |      0.1252 |       0.3007 |   0.0185 | 18.0000 |
| fold1_val2022 | ExtraTrees(n=80,d=12)   |     0.9926 |    0.9772 |   328,916.4993 |  61,743.8507 |      0.1216 |       0.4422 |   0.0154 |  7.6000 |
| fold1_val2022 | HistGB(lr=0.1,iter=200) |     0.9884 |    0.9711 |   370,503.7477 |  72,719.8070 |      0.1432 |       0.4731 |   0.0173 |  1.4000 |
| fold2_val2023 | Dummy(media)            |     0.0000 |   -0.1539 |   950,554.1434 | 595,498.0917 |      2.5561 |       1.5959 |   0.1539 |  0.0000 |
| fold2_val2023 | LinearRegression        |     0.9608 |    0.9332 |   228,665.2262 |  50,326.7367 |      0.2160 |       0.8054 |   0.0276 |  1.3000 |
| fold2_val2023 | Ridge(alpha=1)          |     0.9608 |    0.9331 |   228,825.3183 |  49,222.1701 |      0.2113 |       0.7586 |   0.0277 |  1.0000 |
| fold2_val2023 | RandomForest(n=80,d=12) |     0.9925 |    0.9402 |   216,422.1841 |  39,208.2865 |      0.1683 |       0.2821 |   0.0523 | 21.7000 |
| fold2_val2023 | ExtraTrees(n=80,d=12)   |     0.9922 |    0.9453 |   207,022.9330 |  40,050.2041 |      0.1719 |       0.4555 |   0.0469 | 10.3000 |
| fold2_val2023 | HistGB(lr=0.1,iter=200) |     0.9883 |    0.9436 |   210,220.7626 |  41,983.8644 |      0.1802 |       0.3982 |   0.0448 |  1.6000 |
| fold3_val2024 | Dummy(media)            |     0.0000 |   -0.0000 | 2,247,735.8401 | 800,774.0134 |      1.5025 |       1.5395 |   0.0000 |  0.0000 |
| fold3_val2024 | LinearRegression        |     0.9604 |    0.9693 |   393,864.7655 |  82,441.9980 |      0.1547 |       0.6754 |  -0.0089 |  1.6000 |
| fold3_val2024 | Ridge(alpha=1)          |     0.9604 |    0.9693 |   393,673.0234 |  81,657.1831 |      0.1532 |       0.6389 |  -0.0089 |  1.1000 |
| fold3_val2024 | RandomForest(n=80,d=12) |     0.9917 |    0.9660 |   414,344.4157 |  75,205.2898 |      0.1411 |       0.3182 |   0.0257 | 26.4000 |
| fold3_val2024 | ExtraTrees(n=80,d=12)   |     0.9915 |    0.9768 |   342,397.1627 |  66,019.1047 |      0.1239 |       0.4462 |   0.0147 | 13.4000 |
| fold3_val2024 | HistGB(lr=0.1,iter=200) |     0.9874 |    0.9773 |   338,639.1666 |  74,557.4781 |      0.1399 |       0.3988 |   0.0100 |  1.8000 |

## 4. Promedio por modelo (3 folds)

| modelo                  |   R2_train |   R2_test |      RMSE_test |     MAE_test |   WAPE_test |   sMAPE_test |   R2_gap |
|:------------------------|-----------:|----------:|---------------:|-------------:|------------:|-------------:|---------:|
| ExtraTrees(n=80,d=12)   |     0.9921 |    0.9664 |   292,778.8650 |  55,937.7198 |      0.1391 |       0.4480 |   0.0257 |
| RandomForest(n=80,d=12) |     0.9923 |    0.9601 |   327,222.2479 |  59,332.9220 |      0.1449 |       0.3003 |   0.0322 |
| HistGB(lr=0.1,iter=200) |     0.9880 |    0.9640 |   306,454.5590 |  63,087.0498 |      0.1544 |       0.4234 |   0.0240 |
| Ridge(alpha=1)          |     0.9600 |    0.9595 |   319,589.4566 |  68,902.3302 |      0.1713 |       0.7579 |   0.0004 |
| LinearRegression        |     0.9600 |    0.9596 |   319,591.2346 |  69,909.3815 |      0.1741 |       0.7959 |   0.0004 |
| Dummy(media)            |     0.0000 |   -0.0518 | 1,792,825.1824 | 738,889.9896 |      1.8912 |       1.5644 |   0.0518 |

Modelo con menor WAPE promedio: **ExtraTrees(n=80,d=12)** (R²_test=0.966, WAPE_test=0.139, R²_gap=+0.026).

## 5. Diagnóstico de underfitting y overfitting

El diagnóstico se hace comparando R² en train y R² en test, en lugar de mirar solo R²_test:

- **R²_train < 0.5** sugiere underfitting (el modelo no aprende ni los datos de entrenamiento).
- **R²_train − R²_test > 0.10** sugiere overfitting (memoriza train pero falla en val).
- Gap pequeño + R²_test razonable → modelo que generaliza.

**Modelos con señales de underfitting:**

| modelo       |   R2_train |   R2_test |   WAPE_test |
|:-------------|-----------:|----------:|------------:|
| Dummy(media) |     0.0000 |   -0.0518 |      1.8912 |

Sin modelos con señales claras de overfitting.

**Modelos que generalizan razonablemente:**

| modelo                  |   R2_train |   R2_test |   R2_gap |   WAPE_test |
|:------------------------|-----------:|----------:|---------:|------------:|
| ExtraTrees(n=80,d=12)   |     0.9921 |    0.9664 |   0.0257 |      0.1391 |
| RandomForest(n=80,d=12) |     0.9923 |    0.9601 |   0.0322 |      0.1449 |
| HistGB(lr=0.1,iter=200) |     0.9880 |    0.9640 |   0.0240 |      0.1544 |
| Ridge(alpha=1)          |     0.9600 |    0.9595 |   0.0004 |      0.1713 |
| LinearRegression        |     0.9600 |    0.9596 |   0.0004 |      0.1741 |

El criterio de selección **no es R² máximo** sino la combinación de: WAPE_test bajo, gap train−test bajo y consistencia entre folds.

Medidas para controlar sobreajuste aplicadas en esta etapa:

1. **Validación temporal expanding-window** (no shuffle, no random split).
2. **Profundidad limitada** en árboles (max_depth=12) y boosting (max_depth=8).
3. **Regularización** Ridge para modelos lineales.
4. **Comparación contra baseline Dummy** para detectar señales espurias.
5. **Features rezagadas** (no se usa información del mes t).

## 6. Figuras

- `reports/Imagenes/fase2_01_comparacion_modelos.png` — promedio de R², WAPE, RMSE por modelo.
- `reports/Imagenes/fase2_02_train_vs_test.png` — R² train vs test por modelo (gap = overfit).
- `reports/Imagenes/fase2_03_error_por_fold.png` — WAPE de cada modelo en cada fold.

## 7. Conclusión técnica del equipo

Tras evaluar 6 modelos en 3 ventanas temporales, el equipo decide priorizar `ExtraTrees(n=80,d=12)` como candidato principal para Fase 2. La justificación detallada y la entrega del modelo final se trabajan en `src/12_modelo_final.py` y `reports/fase2_modelo_final.md`.
