# Fase 2 — Cliente objetivo y problema de negocio

## 1. Cliente objetivo

**Distribuidoras eléctricas de servicio público en Chile.** Empresas como Enel Distribución, CGE, Saesa, Frontel y Chilectra Río Maipo, que tienen como negocio principal el suministro y la facturación de energía a clientes finales en zonas concesionadas.

No se orienta a:

- **Generadoras** (Engie, Colbún, AES Gener): su decisión clave es el despacho y los contratos de venta a largo plazo, no la facturación residencial.
- **Transmisoras** (Transelec, ISA, Interchile): operan sobre tarifas reguladas de transmisión sin relación directa con la energía facturada a cliente final.
- **Coordinador Eléctrico Nacional**: opera el sistema, no factura ni compite por clientes.

El dataset usado proviene del sistema CNE / Energía Abierta y reporta facturación de **clientes regulados** (residenciales y no residenciales bajo tarifa regulada), información que cae directamente bajo la operación de una distribuidora.

## 2. Usuario interno dentro de la distribuidora

Cuatro áreas usarían el modelo, cada una con horizonte y agregación distintos:

| Área | Decisión | Horizonte | Agregación |
|---|---|---|---|
| Planificación comercial | Proyectar ingresos por venta de energía | 1–3 meses | Región / comuna |
| Gestión de demanda | Anticipar carga esperada por zona | 1–6 meses | Comuna / tarifa |
| Operaciones | Estimar carga por circuito y subestación | 1–3 meses | Comuna |
| Análisis de clientes | Identificar segmentos con crecimiento o caída | trimestral | Tipo de cliente × tarifa |

El modelo se construye para servir como insumo común para las cuatro áreas, no como herramienta de despacho horario ni de pronóstico de muy corto plazo.

## 3. Problema de negocio

Una distribuidora necesita estimar, antes del cierre del mes `t`, **cuánta energía facturará en el mes `t`** para cada combinación de comuna, tipo de cliente y tarifa. Esta estimación alimenta:

- proyección de ingresos del mes;
- comparación con energía generada/comprada (gap operativo);
- detección temprana de desvíos vs. presupuesto;
- ajuste de campañas comerciales en segmentos específicos.

## 4. Decisión apoyada por el modelo

La salida del modelo es **una proyección agregada por panel `(comuna, tipo_clientes, tarifa)` para el mes siguiente al último observado**. La distribuidora utilizará el pronóstico para:

1. Validar la proyección mensual de ingresos antes del cierre contable.
2. Detectar comunas o tarifas con desviación material vs. el pronóstico (alerta operativa).
3. Comparar segmentos de clientes para priorizar campañas o estudios de demanda.

No se busca reemplazar al ERP de facturación, sino ofrecer un **pronóstico anticipado y desagregado** que hoy se hace con planillas y reglas heurísticas.

## 5. Por qué `energia_kwh` conecta con la operación

`energia_kwh` representa la energía mensual facturada a los clientes regulados de la distribuidora, desagregada por unidad geográfica y tarifaria. Es la variable contable principal: define los ingresos del negocio regulado y refleja el comportamiento agregado de la base de clientes. Toda la cadena operativa (compra de energía, gestión de pérdidas, planificación de circuitos, presupuesto) se mide en última instancia en kWh facturados.

## 6. Criterio de éxito desde negocio

El modelo es útil para la distribuidora si cumple, en conjunto:

1. **MAE relativo por panel** (WAPE) **menor al 15 %** en el horizonte de 1 mes.
2. **Mejora sobre baseline de persistencia** (`energia_kwh_t-1`) en al menos 20 % de RMSE.
3. **Sin uso de información del mes `t`** que no esté disponible al momento de generar el pronóstico (en operación real, el pronóstico debe poder calcularse el día 1 del mes `t`, antes del cierre).
4. **Interpretabilidad mínima**: el equipo debe poder explicar al área usuaria qué variables impulsan el pronóstico de cada comuna.

WAPE = Σ|y - ŷ| / Σ|y| es preferido sobre MAPE porque es robusto a paneles con energía mensual baja (típico en tarifas de baja demanda).

## 7. Cómo se corrige el feedback de Presentación 1

| Feedback del profesor | Corrección en Fase 2 |
|---|---|
| Definir bien para quién es el modelo | Sección 1–2: distribuidora eléctrica y áreas internas concretas. |
| El cliente objetivo debe guiar las decisiones | Las features y la métrica se eligen pensando en el flujo operativo (horizonte 1 mes, agregación panel, WAPE). |
| Conclusiones no deben parecer de IA | Las decisiones de modelado se redactan en primera persona del equipo, sin afirmaciones automáticas. |
| Corregir leakage con lag 1 o 2 | El feature dominante `clientes_facturados` se sustituye por `clientes_facturados_lag1`, `_lag2` y `_lag3`. |
| No usar `clientes_facturados` del mes `t` | Excluido de la matriz de features del modelo final. |
| Cuidar underfitting y overfitting | Validación temporal expanding-window + comparación train/test por modelo + diagnóstico explícito. |
| Validación robusta e interpretación | Tres folds expanding, métricas por fold, error por región/tipo/mes, importancia de variables. |

## 8. Decisión del equipo

Para Presentación 2 el equipo decide:

- **Mantener el target `energia_kwh`** y la unidad panel `(region, comuna, tipo_clientes, tarifa)` definidas en Fase 1.
- **Cambiar la matriz de features** para eliminar toda información contemporánea con el target (mes `t`), incluyendo `clientes_facturados`.
- **Reemplazar el holdout único** por una validación expanding-window con 3 ventanas temporales (2022, 2023, 2024).
- **Reportar overfitting** como diferencia train–test por modelo, no solo R² de test.
- **Reportar error por segmento** (región, tipo de cliente, mes) para que el área comercial entienda dónde el modelo es más útil y dónde no.

El criterio de selección del modelo final será **menor WAPE promedio en validación expanding-window**, no el R² máximo en un único split.
