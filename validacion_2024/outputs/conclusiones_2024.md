# Validación temporal 2024 — conclusiones

Backtesting sobre los 12 meses de 2024 con modelo entrenado hasta 2023-12 (`models/modelo_final.joblib`, ExtraTrees n=80 d=12).

## Métricas globales 2024

| estrategia   |         MAE |         RMSE |   WAPE |     R2 |   MAPE_estable |   MAPE_cobertura |
|:-------------|------------:|-------------:|-------:|-------:|---------------:|-----------------:|
| operacional  | 66,019.1047 | 342,397.1627 | 0.1239 | 0.9768 |         4.5373 |           0.9760 |
| recursiva    | 85,339.2942 | 498,822.5790 | 0.1601 | 0.9508 |         5.3889 |           0.9760 |

MAPE se reporta solo sobre filas con `|real| > 1 kWh` por inestabilidad cerca de cero (cobertura operacional 97.6 %). La métrica de referencia es **WAPE**, robusta a paneles de baja energía.

## Respuestas

**¿Qué estrategia tuvo menor error?** La estrategia **operacional** (WAPE operacional 12.39 % vs recursiva 16.01 %). Es el resultado esperado: la operacional dispone de datos reales del mes anterior, la recursiva acumula su propio error.

**¿En qué meses se equivocó más?** Operacional: mes 1 (WAPE 17.09 %). Recursiva: mes 12 (WAPE 22.42 %).

**¿El error recursivo crece con el tiempo?** Sí: correlación WAPE-vs-mes = 0.54; el WAPE recursivo cambia +5.33 puntos entre enero y diciembre. La degradación es coherente con la acumulación de error al encadenar predicciones.

**¿Sirve para proyectar 2025?** Con cautela, **sí** para la modalidad operacional: el WAPE operacional de 12.39 % cumple el umbral de negocio (≤ 15 %) en el horizonte de 1 mes. La proyección recursiva de 12 meses (estilo 2025 completo sin datos nuevos) tiene WAPE 16.01 %, por lo que para un pronóstico anual conviene re-alimentar el modelo cada mes con la facturación real (modalidad operacional) en lugar de proyectar los 12 meses de una vez.

**¿Qué ajustes podrían mejorar el modelo?**

- Modelar `clientes_facturados` futuro con su propio modelo en vez de naive estacional.
- Incorporar exógenas con lag (clima, días hábiles, festivos) para los meses de mayor error.
- Intervalos de predicción (bootstrap o cuantílica) para acotar el riesgo en la proyección recursiva.
- Modelos por segmento (región o tipo de cliente) en las comunas/tarifas de mayor error absoluto.
- Tuning de hiperparámetros (no realizado en esta etapa).

## Verificación anti-leakage

- Serie real: 2015-01-01 -> 2024-12-01
- Para predecir 2024-01: lag1=2023-12-01 (<= 2023-12 OK), lag12=2023-01-01
- Recursiva: energia 2024 inicia en naive estacional 2023 y se sobre-escribe con predicciones; no se lee energia real de 2024 para construir features.
