# Tarea 5 — Balance de la versión resuelta

Balance del [notebook resuelto](resuelto/M6U5_Tarea_5_Resuelto.ipynb) que se envió a UNCode.

> **Alcance.** La plantilla sin resolver no se archivó y el notebook se guardó sin salidas, así que este balance no compara celda por celda ni reproduce la calificación. Describe lo que se escribió y contrasta cada respuesta con lo que dicen los datos.

## 1. En una línea

**Se resolvieron los 4 puntos calificados con 29 líneas de código,** 25 de ellas en la función de reportes que sirve para los cuatro casos. **Tres de los cuatro diagnósticos coinciden con lo que muestran los datos; el tercero difiere en un campo.**

| | Valor |
|---|---:|
| Celdas | 43 |
| Celdas de código | 19 |
| Salidas guardadas | 0 |
| Puntos calificados resueltos | 4 de 4 |
| Calificación en UNCode | Sin confirmar |

## 2. Lo que se escribió en cada punto

| Punto | Celda | Líneas | Qué se escribió |
|---|---|---:|---|
| 1 | 16 · reportes | 25 | Imports compatibles con las dos versiones de Evidently, el `ColumnMapping` y la función `reportes`, que genera los tres reportes de un caso |
| 1 | 17 · `answer1` | 1 | `{"feature": True, "label": False, "concept": False}` |
| 2 | 22 y 23 | 2 | `reportes(df2)` y `answer2 = {"feature": False, "label": True, "concept": False}` |
| 3 | 28 y 29 | 2 | `reportes(df3)` y `answer3 = {"feature": False, "label": True, "concept": True}` |
| 4 | 34 y 35 | 2 | `reportes(df4)` y `answer4 = {"feature": True, "label": True, "concept": True}` |
| | **Total** | **29** | |

## 3. La decisión que vale la pena destacar

El enunciado pide analizar cuatro casos con los mismos tres reportes. En lugar de repetir el bloque cuatro veces, se escribió una función `reportes(nuevo)` y se llamó una vez por caso. Son veinte líneas menos y, sobre todo, la garantía de que los cuatro casos se miran con el mismo criterio.

A eso se sumó un detalle de compatibilidad que el enunciado no pedía: los imports van dentro de un `try` porque Evidently cambió de interfaz en la versión 0.7 y movió la anterior a `evidently.legacy`. Con eso el notebook corre tanto con la versión del curso, la 0.3.1, como con la que instala hoy `pip`.

## 4. Las respuestas frente a lo que dicen los datos

Los cinco conjuntos se descargaron y se compararon de nuevo, sin Evidently, con pruebas de Kolmogórov-Smirnov sobre cada columna y con el desempeño del modelo en cada caso.

| Caso | Entradas | Etiqueta | Desempeño del modelo | Diagnóstico que dan los datos | Respuesta entregada |
|---|---|---|---|---|---|
| `df1` | Cambian, valor p de 0 en las cuatro columnas | Idéntica, valor p de 1 | Intacto, R² de 1,000 | Solo entradas | ✅ Coincide |
| `df2` | Idénticas fila por fila | Más dispersa, desviación de 1,62 frente a 1,28 | Se degrada, R² de 0,616 | Solo etiqueta | ✅ Coincide |
| `df3` | Idénticas fila por fila | **Idéntica, valor p de 1** | Se derrumba, R² de −14,4 | **Solo concepto** | ⚠️ Difiere: se marcó también la etiqueta |
| `df4` | Cambian | Cambia, desviación de 5,22 frente a 1,28 | Se derrumba, R² de −0,815 | Los tres | ✅ Coincide |

**Qué pasó en el tercer caso.** El reporte `TargetDriftPreset` de Evidently examina dos columnas, `target` y `prediction`. En `df3` la que se desplazó fue la predicción del modelo, no la etiqueta: la distribución de `target` es exactamente la del conjunto original, con la misma media y la misma desviación. Marcar la etiqueta como desplazada es el error natural al leer ese reporte, y es justamente lo que el caso quiere enseñar a distinguir.

Los cuatro casos forman una secuencia didáctica clara: entradas, etiqueta, concepto y los tres juntos.

**Qué hacer con esto.** Conviene revisar en UNCode el resultado de la prueba `Test 3_1`. Si quedó en cero y la tarea sigue abierta, basta con cambiar un campo y volver a enviar:

```python
answer3 = {"feature": False, "label": False, "concept": True}
```

## 5. Lo que quedó sin registro

| Qué | Estado |
|---|---|
| Salidas de los reportes de Evidently | No se guardaron en el notebook |
| Resultado de las cuatro pruebas | Sin confirmar |
| Envío final | Sin confirmar |

Las salidas de Evidently son páginas interactivas que pesan varios megabytes cada una, así que guardarlas habría hecho el notebook inmanejable. Para dejar constancia del resultado alcanza con una captura de la página de la tarea en UNCode.

## 6. Qué aporta esta tarea al proyecto aplicado

La Fase 4 del proyecto incluyó un módulo de monitoreo que compara cada lote de producción con la población de entrenamiento. Esta tarea es la teoría de ese módulo: allí se vigilan los tres mismos desplazamientos, con el índice de estabilidad de la población en lugar de Evidently, y el proyecto encontró el mismo patrón que el caso `df1`, entradas que se mueven con el tiempo mientras el perfil del cliente se mantiene.
