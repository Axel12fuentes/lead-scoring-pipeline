# Lead Scoring Pipeline

Modelo de priorización de leads para una institución de educación continua. Ordena la base de prospectos de 1 a 5 según probabilidad de compra, para que el equipo comercial concentre el esfuerzo donde hay retorno.

**Resultado:** atendiendo el 25% de leads mejor calificados se captura el **75% de las ventas** (lift 2.94x sobre selección aleatoria).

---

## Contexto

El área comercial recibe ~44,000 leads por cosecha mensual, con una tasa de conversión de **1.01%**. Los asesores contactaban la base sin criterio de priorización: mismo esfuerzo para un lead que consultó cinco veces esta semana que para uno que dejó su número hace ocho meses y no volvió.

Con 99 de cada 100 leads sin intención real de compra, el costo de oportunidad de no priorizar es alto.

## Problema

Construir un modelo que estime la probabilidad de compra de cada lead usando únicamente información de comportamiento previo (consultas, canales, recencia), y traducirla en un score operativo que el equipo comercial pueda usar sin saber de modelos.

Restricciones del contexto:

- **Sin identificador de estudiante.** La única llave disponible es el número de celular.
- **Desbalance severo.** ~1% de positivos.
- **Datos de origen sucios.** Formularios web sin validación, con registros de prueba y números inválidos.

## Solución

### 1. ETL y limpieza (`etl.ipynb`)

Consolidación de tres cosechas mensuales, agregación a nivel lead y construcción de la tabla de features.

Decisiones de limpieza documentadas:

| Hallazgo | Volumen | Decisión |
|---|---|---|
| Celulares en formato local (9 dígitos, sin código de país) | ~2,200 | **Recuperados** — se descartaban en silencio |
| Números con patrón de teclado (`987654321`, `912345678`) | — | Excluidos: registros de prueba, nombres tipo `asdasd` |
| Leads internacionales (Ecuador, Colombia, Argentina, México) | ~3.5% | Excluidos por alcance: la normalización es peruana |
| Celulares con 5+ identidades distintas asociadas | ~20 | Excluidos: números compartidos o de asesores |
| Celulares con 2-4 identidades | 5.2% | **Marcados**, no excluidos — se usa como feature |

### 2. Feature engineering

18 variables de comportamiento: volumen de consultas por tipo de producto, distribución por canal de origen, recencia por canal, y flags de "nunca tuvo consulta por este canal".

**Variables excluidas a propósito:**

- **`segmento` (RFM) — por *data leakage*.** El snapshot RFM disponible es un corte único (matriculados históricos hasta abril) aplicado igual a las tres cosechas. Eso significa que "tener segmento" incluye matrículas ocurridas *dentro* de las ventanas que se quieren predecir: la variable contiene el futuro. Incluirla habría inflado las métricas sin aportar capacidad predictiva real. Reincorporable solo si se reconstruye el RFM con un corte propio por cosecha.
- **`PAIS`** — 92% nulo y sin varianza en el resto.

### 3. Modelo (`scoring.py`)

Random Forest con `class_weight='balanced'` e hiperparámetros conservadores (`max_depth=8`, `min_samples_leaf=20`) por el desbalance: un modelo profundo memoriza el ruido de la clase minoritaria.

**Validación temporal, no aleatoria.** Se entrena con las dos cosechas más antiguas y se evalúa sobre la más reciente, replicando el uso real del modelo: scorear leads futuros con información pasada. Un split aleatorio mezclaría periodos y sobreestimaría el rendimiento.

Los cortes de quintiles se calculan sobre el set de entrenamiento y se aplican tal cual a test y a producción, para que los scores sean comparables entre corridas.

---

## Resultados

Métricas sobre la cosecha de test (45,978 leads, 466 compras, nunca vistos en entrenamiento):

| Métrica | Valor |
|---|---|
| AUC-ROC (test) | **0.827** |
| AUC-ROC (train) | 0.889 |
| Brecha train-test | 0.062 |
| Average Precision | 0.069 (baseline: 0.010) |

**Lift por score:**

| Score | Leads | % de leads | Conversión | % de ventas | % ventas acum. | Lift |
|---|---|---|---|---|---|---|
| 1 | 11,775 | 25.6% | 2.98% | 75.3% | 75.3% | **2.94x** |
| 2 | 8,683 | 18.9% | 0.80% | 14.8% | 90.1% | 0.78x |
| 3 | 7,864 | 17.1% | 0.23% | 3.9% | 94.0% | 0.23x |
| 4 | 9,371 | 20.4% | 0.18% | 3.7% | 97.6% | 0.18x |
| 5 | 8,285 | 18.0% | 0.13% | 2.4% | 100.0% | 0.13x |

Los dos primeros scores concentran el 90% de las ventas en el 44% de la base.

### Hallazgo de negocio

Las variables de **canal orgánico** dominan la predicción:

| Variable | Importancia |
|---|---|
| `DIAS_ULT_ORG_IMP` (recencia de consulta orgánica) | 0.190 |
| `TOTAL_CONSULTAS_ORG` | 0.156 |
| `TOTAL_CONSULTAS` | 0.112 |
| `DIAS_ULT_CONS` (recencia general) | 0.098 |
| `NUNCA_ORG` | 0.095 |

Las tres variables de canal orgánico suman **44% de la importancia total**, mientras que todas las variables de pauta pagada juntas llegan al 12%. Un lead que consulta espontáneamente vale sustancialmente más que uno captado por anuncio, lo que tiene implicancias directas en asignación de presupuesto de marketing.

---

## Limitaciones conocidas

**Resolución de identidad.** El pipeline usa el celular como llave por ausencia de un ID de estudiante. Se evaluó una llave compuesta (nombre + celular + email) y se descartó: la agrupación de identidades es una operación *global* — un lead nuevo puede unir dos grupos que antes estaban separados — y por lo tanto no es productivizable lead por lead sin infraestructura adicional.

*Mitigación implementada:* detección de identidades inconsistentes por fuzzy matching sobre nombres normalizados, con exclusión de casos extremos y marcado del resto como feature.

*Diseño propuesto:* tabla maestra `persona_id` persistente, con matching incremental por prioridad (email exacto → celular exacto → fuzzy sobre nombre) y proceso batch de reconciliación para fusiones.

**Tamaño de la muestra de test.** 466 compras es suficiente para medir, pero los intervalos de confianza sobre las tasas de conversión por score son amplios.

**Sin monitoreo de drift.** El modelo no incluye alertas de degradación. En producción requeriría reentrenamiento periódico y seguimiento de la distribución de features.

---

## Estructura

```
├── etl.ipynb        # Limpieza, normalización y construcción de features
├── scoring.py       # Entrenamiento, evaluación temporal y scoring
├── .gitignore
└── README.md
```

## Uso

```bash
pip install pandas numpy scikit-learn openpyxl
python scoring.py
```

Configurar `RUTA_ENTRADA` y `RUTA_SALIDA` en el bloque de configuración del script.

**Salidas:** Excel con el score por lead, tabla de lift, y el modelo serializado (`.pkl`) con las features, los cortes de quintiles y la versión de scikit-learn necesarias para scorear leads nuevos.

## Stack

Python · pandas · scikit-learn · MySQL

---

## Nota sobre los datos

Este repositorio contiene únicamente el código. Los datos de origen incluyen información personal de leads reales y no se publican. Los nombres de la institución y de los productos fueron reemplazados por identificadores genéricos.
