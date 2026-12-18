# Taller 5 — Evaluación y reiteración de modelos

> **Alcance.** La plantilla sin resolver no se archivó. Este enunciado se reconstruyó a partir del notebook resuelto, conservando los textos de la tarea y la estructura de los cuatro puntos calificados.

| | |
|---|---|
| **Curso en UNCode** | `MAPEDDACML-GroupMLDS-6-2026-2` |
| **Tarea** | [Taller 5: evaluación y reiteración de modelos](https://uncode.unal.edu.co/course/MAPEDDACML-GroupMLDS-6-2026-2/f13c54ae-bbea-44cc-9f85-b2be1482fb5d) |
| **Librería principal** | Evidently 0.3.1 |
| **Entorno indicado** | Python 3.10.11 |

## Qué se pide

Un modelo ya entrenado se enfrenta, meses después, a cuatro versiones nuevas del conjunto de datos. En cada una hay algún tipo de desplazamiento, y hay que identificar cuál.

```text
└── orig
    ├── df1
    ├── df2
    ├── df3
    └── df4
```

`orig` es el conjunto original, el de referencia. Los cuatro `df` son versiones que se adquirieron tiempo después.

Todos tienen las mismas columnas:

| Columna | Qué es |
|---|---|
| `col0` a `col3` | Entradas del modelo |
| `target` | Etiqueta real |
| `prediction` | Lo que predijo el modelo |

## Los datos

```python
orig = pd.read_parquet("https://raw.githubusercontent.com/mindlab-unal/mlds6-datasets/main/u5/orig.parquet")
df1 = pd.read_parquet("https://raw.githubusercontent.com/mindlab-unal/mlds6-datasets/main/u5/case1.parquet")
df2 = pd.read_parquet("https://raw.githubusercontent.com/mindlab-unal/mlds6-datasets/main/u5/case2.parquet")
df3 = pd.read_parquet("https://raw.githubusercontent.com/mindlab-unal/mlds6-datasets/main/u5/case3.parquet")
df4 = pd.read_parquet("https://raw.githubusercontent.com/mindlab-unal/mlds6-datasets/main/u5/case4.parquet")
```

## Puntos calificados

Los cuatro puntos son el mismo ejercicio sobre un conjunto distinto. En cada uno hay que generar reportes con Evidently y llenar un diccionario con el diagnóstico.

| Punto | Conjunto a comparar con `orig` | Variable calificada | Prueba |
|---|---|---|---|
| 1 | `df1` | `answer1` | Test 1_1 |
| 2 | `df2` | `answer2` | Test 2_1 |
| 3 | `df3` | `answer3` | Test 3_1 |
| 4 | `df4` | `answer4` | Test 4_1 |

**Forma de la respuesta,** igual en los cuatro puntos:

```python
# VARIABLE CALIFICADA answerN:
answerN = {"feature": True, "label": True, "concept": True}
```

Cada campo se marca como verdadero si ese tipo de desplazamiento está presente. El ejemplo de la pista, con los tres en verdadero, indica que se encontraron los tres.

**Pista que da el enunciado.** Se recomienda usar los reportes de Evidently para analizar los datos.

## Entrega

```python
grader.run_test("Test 1_1", globals())   # y las demás pruebas
grader.submit_task(globals())
```

## Qué hay que saber para resolverla

| Tipo de desplazamiento | Qué cambia | Reporte de Evidently que lo muestra |
|---|---|---|
| De entradas, *feature drift* | La distribución de `col0` a `col3` | `DataDriftPreset` |
| De la etiqueta, *label drift* | La distribución de `target` | `TargetDriftPreset` |
| Del concepto, *concept drift* | La relación entre entradas y etiqueta, que se nota en el desempeño | `RegressionPreset` |

Para que Evidently sepa qué papel cumple cada columna hay que pasarle un `ColumnMapping` con el nombre de la etiqueta, el de la predicción y la lista de entradas numéricas.
