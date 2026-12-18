# Tarea 5 — Evaluación y reiteración de modelos

| | |
|---|---|
| **Unidad** | Metodologías Ágiles · Unidad 5: Evaluación e iteración de modelos |
| **Calificación** | Automática en UNCode · [página de la tarea](https://uncode.unal.edu.co/course/MAPEDDACML-GroupMLDS-6-2026-2/f13c54ae-bbea-44cc-9f85-b2be1482fb5d) |
| **Estado** | Resuelta y enviada · calificación sin confirmar, el notebook se guardó sin salidas |

Identificación de los tres tipos de desplazamiento, de entradas, de la etiqueta y del concepto, sobre cuatro versiones de un conjunto de datos, con reportes de Evidently.

## Contenido

| Parte | Archivos | Estado |
|---|---|---|
| **1 · Enunciado** | [enunciado.md](plantilla/enunciado.md) | Reconstruido a partir del notebook resuelto; la plantilla sin resolver no se archivó |
| **2 · Resuelto** | [notebook resuelto](resuelto/M6U5_Tarea_5_Resuelto.ipynb) · [notebook explicado](resuelto/M6U5_Tarea_5_Explicado.ipynb) · [paso_a_paso.md](resuelto/paso_a_paso.md) · [guía de estudio en PDF](resuelto/Tarea5_Guia_de_estudio.pdf) | Completo. El notebook explicado trae, antes de cada celda de código, su objetivo y qué hace cada parte; la guía añade teoría, figuras con los datos de la tarea, el análisis del tercer caso y autoevaluación |
| **3 · Balance** | [balance.md](balance.md) | Completo: 29 líneas escritas y las cuatro respuestas contrastadas con los datos |

## Los cuatro casos

| Caso | Entradas | Etiqueta | Desempeño | Qué es |
|---|---|---|---|---|
| `df1` | Cambian | Igual | Intacto | Desplazamiento de entradas |
| `df2` | Iguales | Más dispersa | Baja | Desplazamiento de la etiqueta |
| `df3` | Iguales | Igual | Se derrumba | Desplazamiento del concepto |
| `df4` | Cambian | Cambia | Se derrumba | Los tres |

## Pendiente

- **Revisar en UNCode el resultado de la prueba `Test 3_1`.** Los datos del tercer caso indican que la etiqueta no se desplazó, y la respuesta enviada la marca como desplazada. El contraste completo está en el [balance](balance.md).
- Guardar una captura de la calificación, ya que el notebook no conserva las salidas.
