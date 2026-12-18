# Tarea 5 — Evaluación y reiteración de modelos · Paso a paso

| | |
|---|---|
| **Módulo** | Metodologías Ágiles, MLDS 6 · Unidad 5: Evaluación e iteración de modelos |
| **Archivos** | [enunciado](../plantilla/enunciado.md) · [notebook resuelto](M6U5_Tarea_5_Resuelto.ipynb) · [versión explicada celda por celda](M6U5_Tarea_5_Explicado.ipynb) · [guía de estudio en PDF](Tarea5_Guia_de_estudio.pdf) · [balance](../balance.md) |
| **Calificación** | Automática en **UNCode** · [página de la tarea](https://uncode.unal.edu.co/course/MAPEDDACML-GroupMLDS-6-2026-2/f13c54ae-bbea-44cc-9f85-b2be1482fb5d) |
| **Resultado** | Sin confirmar; el notebook se guardó sin salidas |
| **Entorno indicado** | Python 3.10.11 · Evidently 0.3.1 |
| **Estructura** | 43 celdas · 4 puntos calificados · 4 pruebas y envío final |

## 1. De qué trata la tarea

Un modelo entrenado hace meses sigue respondiendo todos los días. La pregunta de esta unidad es si todavía sirve, y si no sirve, por qué dejó de servir. La tarea presenta cuatro versiones del conjunto de datos adquiridas después del original y pide identificar qué cambió en cada una.

| Si cambia | Se llama | Qué significa para el negocio |
|---|---|---|
| La distribución de las entradas | Desplazamiento de entradas | Está llegando otra clientela, otra época u otro proceso de captura |
| La distribución de la etiqueta | Desplazamiento de la etiqueta | Cambió el comportamiento que se quiere predecir |
| La relación entre ambas | Desplazamiento del concepto | Lo aprendido dejó de valer, aunque los datos se vean iguales |

La distinción no es académica: cada una se arregla distinto. El de entradas puede no requerir nada, si la relación se mantiene. El de la etiqueta obliga a revisar la calibración. El del concepto obliga a reentrenar.

## 2. Flujo de la solución

```mermaid
flowchart LR
    A[orig · conjunto de referencia] --> F{reportes de Evidently}
    B[df1] --> F
    C[df2] --> F
    D[df3] --> F
    E[df4] --> F
    F --> G[DataDriftPreset<br>entradas]
    F --> H[TargetDriftPreset<br>etiqueta]
    F --> I[RegressionPreset<br>desempeño]
    G --> J[answer1 a answer4]
    H --> J
    I --> J
    J --> K[grader.run_test y submit_task]
```

## 3. Preparación, celdas 0 a 13

1. **Conexión a UNCode:** se instala `rlxcrypt`, se descarga `session.pye` y se crea el objeto `grader` con el identificador de la tarea.
2. **Instalación de Evidently:** la librería con la que se comparan dos conjuntos de datos y se obtiene un reporte por cada tipo de desplazamiento.
3. **Carga de los datos:** cinco archivos parquet leídos directamente desde el repositorio del curso. Las seis columnas son iguales en los cinco: `col0` a `col3` como entradas, `target` como valor real y `prediction` como lo que predijo el modelo.

Tener `target` y `prediction` dentro del mismo archivo es lo que permite medir el desempeño del modelo en cada versión sin volver a entrenarlo.

## 4. La herramienta: una función para los cuatro casos

El enunciado plantea cuatro veces el mismo ejercicio. La solución lo aprovecha y escribe una sola función, en la celda 16:

```python
cm = ColumnMapping(target="target", prediction="prediction",
                   numerical_features=["col0", "col1", "col2", "col3"])

def reportes(nuevo):
    r = Report(metrics=[DataDriftPreset()])       # entradas
    r.run(reference_data=orig, current_data=nuevo, column_mapping=cm); r.show(mode="inline")
    r = Report(metrics=[TargetDriftPreset()])     # etiqueta
    r.run(reference_data=orig, current_data=nuevo, column_mapping=cm); r.show(mode="inline")
    r = Report(metrics=[RegressionPreset()])      # desempeño
    r.run(reference_data=orig, current_data=nuevo, column_mapping=cm); r.show(mode="inline")
```

Tres detalles de esa celda:

- **El `ColumnMapping` no es opcional.** Sin él, Evidently trataría `target` y `prediction` como dos entradas más y el reporte de desempeño no tendría sentido.
- **Los imports van dentro de un `try`.** Evidently cambió de interfaz en la versión 0.7 y movió la anterior a `evidently.legacy`. El bloque hace que el notebook corra con la versión del curso y con la actual.
- **Cada caso se mira con el mismo criterio,** porque es el mismo código.

## 5. Los cuatro casos, uno por uno

### Caso 1 · `df1`

Las cuatro columnas de entrada cambian de distribución. La etiqueta queda idéntica y el modelo sigue acertando exactamente igual que en el original.

**Diagnóstico:** solo desplazamiento de entradas. `answer1 = {"feature": True, "label": False, "concept": False}`

### Caso 2 · `df2`

Las entradas son idénticas, fila por fila. Lo que cambió es la etiqueta, que se volvió más dispersa: su desviación pasa de 1,28 a 1,62. El desempeño baja, con un coeficiente de determinación de 0,616, pero la relación entre entradas y etiqueta se mantiene.

**Diagnóstico:** solo desplazamiento de la etiqueta. `answer2 = {"feature": False, "label": True, "concept": False}`

### Caso 3 · `df3`, el engañoso

Las entradas son idénticas y la etiqueta también. Nada se ve raro por separado. Y sin embargo la predicción del modelo se separó por completo del valor real: el coeficiente de determinación cae a −14,4.

Es el caso que da nombre a la unidad, porque es el que no se detecta mirando los datos de entrada. Solo aparece cuando se compara lo que el modelo predice con lo que ocurre.

**Diagnóstico que dan los datos:** solo desplazamiento del concepto.

**Lo que se respondió:** `answer3 = {"feature": False, "label": True, "concept": True}`

La diferencia está en el campo de la etiqueta. El reporte `TargetDriftPreset` examina dos columnas, `target` y `prediction`, y aquí la que se desplazó fue la segunda. La distribución de `target` es exactamente la del original. El detalle está contrastado en el [balance](../balance.md), con la corrección sugerida.

### Caso 4 · `df4`

Cambian las entradas, cambia la etiqueta, con una desviación que pasa de 1,28 a 5,22, y el desempeño se derrumba. Los tres desplazamientos a la vez.

**Diagnóstico:** los tres. `answer4 = {"feature": True, "label": True, "concept": True}`

## 6. Resumen de los cuatro casos

| Caso | Entradas | Etiqueta | Desempeño | Qué es |
|---|---|---|---|---|
| `df1` | Cambian | Igual | Intacto | Desplazamiento de entradas |
| `df2` | Iguales | Más dispersa | Baja | Desplazamiento de la etiqueta |
| `df3` | Iguales | Igual | Se derrumba | Desplazamiento del concepto |
| `df4` | Cambian | Cambia | Se derrumba | Los tres |

Los cuatro casos recorren la combinación completa, de lo más visible a lo más silencioso.

## 7. Qué se lleva uno de esta tarea

- **Mirar solo las entradas no alcanza.** El caso 3 pasa todos los controles de datos y aun así el modelo está roto.
- **El desempeño es el único juez.** Y exige algo que no siempre se tiene: saber qué pasó de verdad, es decir, la etiqueta real.
- **Cada desplazamiento pide una respuesta distinta:** el de entradas puede no requerir nada, el de la etiqueta obliga a revisar la calibración y el del concepto obliga a reentrenar.
- **Los reportes de Evidently hay que leerlos con cuidado,** sabiendo qué columnas mira cada uno. El reporte de la etiqueta también examina la predicción, y confundir las dos cambia el diagnóstico.

## 8. Relación con el proyecto aplicado

La Fase 4 del proyecto de depósitos a término puso en producción el modelo con un módulo de monitoreo que hace esto mismo en cada lote: compara la población que llega con la del entrenamiento y marca el estado en estable, aviso o alerta. Allí se usó el índice de estabilidad de la población en lugar de Evidently, por no agregar una dependencia pesada al despliegue, pero las tres preguntas son las de esta tarea.

El proyecto encontró en sus propios datos el caso `df1`: los indicadores económicos se desplazan con el tiempo mientras el perfil del cliente se mantiene estable. Y la prueba temporal mostró lo otro, que el desempeño cae cuando se entrena con el pasado y se evalúa con el futuro, que es el caso `df3`.
