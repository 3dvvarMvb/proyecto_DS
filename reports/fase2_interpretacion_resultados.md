# Fase 2 — Interpretación de resultados del modelo final

## 1. Objetivo de esta etapa

El modelo final tiene métricas globales razonables (WAPE 12.4 %, R² 0.977 en test 2024). Esta etapa responde a una pregunta operativa: **¿dónde sirve el modelo para la distribuidora y dónde no?**.

Para responderlo se descompone el error por región, tipo de cliente, tarifa y mes.

## 2. Error por región

| region                                         |          n |          MAE |   WAPE |   energia_total_kwh |
|:-----------------------------------------------|-----------:|-------------:|-------:|--------------------:|
| Región de Antofagasta                          |   780.0000 |  67,819.7999 | 0.0682 |    775,339,134.0000 |
| Región de Arica y Parinacota                   |   212.0000 |  90,025.4856 | 0.0733 |    260,404,935.0000 |
| Región de Valparaíso                           | 6,411.0000 |  34,418.2760 | 0.0801 |  2,753,811,163.0000 |
| Región de Tarapacá                             |   703.0000 |  45,360.8359 | 0.0808 |    394,519,854.0000 |
| Región de Coquimbo                             | 2,342.0000 |  41,667.0013 | 0.0928 |  1,049,212,267.0000 |
| Región del Biobío                              | 4,806.0000 |  44,244.5562 | 0.1026 |  2,071,144,421.0000 |
| Región de Magallanes y de la Antártica Chilena |   660.0000 |  56,852.1079 | 0.1095 |    342,634,508.0000 |
| Región de Los Lagos                            | 4,717.0000 |  36,952.7811 | 0.1182 |  1,474,528,126.0000 |
| Región de Atacama                              | 1,334.0000 |  34,473.0497 | 0.1195 |    384,397,506.0000 |
| Región de Ñuble                                | 3,012.0000 |  29,203.1321 | 0.1249 |    703,861,293.0000 |
| Región Aisén del Gral.Carlos Ibáñez del Campo  |   926.0000 |  25,241.4467 | 0.1316 |    177,502,848.0000 |
| Región Metropolitana de Santiago               | 7,484.0000 | 198,864.0613 | 0.1319 | 11,245,841,623.0000 |
| Región del Maule                               | 4,690.0000 |  49,171.0098 | 0.1348 |  1,709,851,943.0000 |
| Región del Libertador Gral. Bernardo O’Higgins | 4,801.0000 |  44,856.2865 | 0.1430 |  1,504,685,019.0000 |
| Región de Los Ríos                             | 2,019.0000 |  43,409.0818 | 0.1441 |    608,192,604.0000 |
| Región de La Araucanía                         | 5,315.0000 |  54,400.9383 | 0.2296 |  1,258,666,417.0000 |

- Región con menor error relativo: **Región de Antofagasta** (WAPE 6.8 %).
- Región con mayor error relativo: **Región de La Araucanía** (WAPE 23.0 %).
- El modelo es más útil para planificación comercial en regiones donde el WAPE ≤ 15 %.

## 3. Error por tipo de cliente

| tipo_clientes   |           n |          MAE |   WAPE |   energia_total_kwh |
|:----------------|------------:|-------------:|-------:|--------------------:|
| Residencial     |  6,616.0000 | 245,908.9507 | 0.0989 | 16,444,455,763.0000 |
| No Residencial  | 43,596.0000 |  38,719.5537 | 0.1636 | 10,270,137,898.0000 |

El segmento residencial suele ser más predecible por su estacionalidad estable; no residencial concentra a clientes con consumos heterogéneos y picos discretos. Las decisiones de campaña comercial deberían tener en cuenta este diferencial.

## 4. Error por tarifa (top 10 con mayor WAPE)

| tarifa   |          n |         MAE |    WAPE |   energia_total_kwh |
|:---------|-----------:|------------:|--------:|--------------------:|
| BT41     |     4.0000 |  6,200.4529 | 12.9378 |          1,917.0000 |
| TRBT2    |    36.0000 |  3,085.6325 |  2.5315 |         43,881.0000 |
| BT4.2    | 1,047.0000 |  7,253.6795 |  0.8789 |      8,314,819.0000 |
| TRBT3    |   202.0000 |  2,008.7823 |  0.8442 |        480,646.0000 |
| TRAT3    |    33.0000 |  1,833.9505 |  0.6379 |         94,872.0000 |
| AT4.1    | 1,843.0000 |  7,612.8511 |  0.6235 |     22,102,418.0000 |
| TRAT1    | 2,127.0000 |  4,800.4392 |  0.6011 |     16,850,464.0000 |
| BT4.1    | 1,832.0000 |  6,927.9905 |  0.5040 |     25,059,147.0000 |
| AT41     |    14.0000 | 12,384.5851 |  0.5033 |        344,500.0000 |
| BT5      |   164.0000 |  3,575.3373 |  0.4636 |      1,264,811.0000 |

Tarifas con WAPE alto son las menos numerosas o las que tienen variación discreta en consumo. Para esas tarifas, la distribuidora debería complementar el pronóstico con revisión manual.

## 5. Error por mes

|     mes |          n |         MAE |   WAPE |   energia_total_kwh |
|--------:|-----------:|------------:|-------:|--------------------:|
|  1.0000 | 4,146.0000 | 92,495.4100 | 0.1709 |  2,236,100,963.0000 |
|  2.0000 | 4,141.0000 | 67,296.7075 | 0.1209 |  2,301,166,797.0000 |
|  3.0000 | 4,138.0000 | 62,910.0952 | 0.1195 |  2,177,610,793.0000 |
|  4.0000 | 4,153.0000 | 52,393.5774 | 0.1022 |  2,117,619,759.0000 |
|  5.0000 | 4,188.0000 | 64,763.9566 | 0.1194 |  2,270,304,569.0000 |
|  6.0000 | 4,167.0000 | 81,285.3173 | 0.1428 |  2,371,857,719.0000 |
|  7.0000 | 4,198.0000 | 59,089.9065 | 0.1015 |  2,438,024,865.0000 |
|  8.0000 | 4,202.0000 | 50,203.5132 | 0.0869 |  2,425,067,203.0000 |
|  9.0000 | 4,192.0000 | 60,614.7837 | 0.1173 |  2,165,263,375.0000 |
| 10.0000 | 4,207.0000 | 61,893.3894 | 0.1235 |  2,107,193,950.0000 |
| 11.0000 | 4,241.0000 | 61,293.6333 | 0.1251 |  2,071,149,957.0000 |
| 12.0000 | 4,239.0000 | 78,199.1572 | 0.1629 |  2,033,233,711.0000 |

La curva mes a mes permite identificar si el modelo se degrada en transiciones estacionales (invierno → primavera, verano → otoño). Si el WAPE sube en meses específicos, esos son los puntos donde la distribuidora debería tener procedimiento de respaldo.

## 6. Paneles con mayor error absoluto (top 10 por MAE)

| region                           | comuna      | tipo_clientes   | tarifa   |       MAE |   energia_total |
|:---------------------------------|:------------|:----------------|:---------|----------:|----------------:|
| Región Metropolitana de Santiago | Las Condes  | Residencial     | BT1A     | 5,561,363 |       422845259 |
| Región de La Araucanía           | Temuco      | Residencial     | BT1A     | 5,184,247 |         4730803 |
| Región Metropolitana de Santiago | Santiago    | Residencial     | BT1A     | 4,755,762 |       529378356 |
| Región Metropolitana de Santiago | Maipú       | Residencial     | BT1A     | 4,747,496 |       414958248 |
| Región Metropolitana de Santiago | Ñuñoa       | Residencial     | BT1A     | 4,628,578 |       298121507 |
| Región Metropolitana de Santiago | Santiago    | No Residencial  | BT4.3    | 4,371,939 |       248695246 |
| Región Metropolitana de Santiago | Providencia | Residencial     | BT1A     | 4,306,162 |       248685644 |
| Región Metropolitana de Santiago | La Florida  | Residencial     | BT1A     | 3,632,806 |       359116981 |
| Región Metropolitana de Santiago | Puente Alto | Residencial     | BT1a     | 2,780,764 |       445624915 |
| Región Metropolitana de Santiago | Pudahuel    | No Residencial  | AT4.3    | 2,109,557 |       103337948 |

Estos paneles concentran error absoluto, no necesariamente error relativo. Suelen ser combinaciones de alto volumen donde un error porcentual moderado se traduce en kWh absolutos grandes. La distribuidora puede priorizar campañas o revisiones en estos paneles porque concentran la mayor parte del impacto operativo del modelo.

## 7. Conexión con decisiones de la distribuidora

El equipo entrega tres recomendaciones operativas:

1. **Planificación comercial mensual**: usar el pronóstico tal cual para regiones con WAPE ≤ 15 %; complementar con revisión manual donde el WAPE es mayor.
2. **Gestión de demanda**: el modelo predice la energía facturada agregada por panel, no carga horaria; sirve como cota superior para la demanda esperada, no como pronóstico operativo de corto plazo.
3. **Análisis de clientes**: el desglose por tipo de cliente y tarifa permite identificar segmentos con desviaciones estructurales del modelo, que pueden indicar cambios reales en el comportamiento (nuevos clientes, cambios tarifarios, churn).

## 8. Figuras

- `reports/Imagenes/fase2_07_error_por_region.png`
- `reports/Imagenes/fase2_08_error_por_tipo_cliente.png`
- `reports/Imagenes/fase2_09_error_por_mes.png`
