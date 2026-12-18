# Unidad 5 — Evaluación e iteración de modelos

Cómo saber si un modelo en producción sigue sirviendo: diseño experimental, monitoreo del desplazamiento de los datos y criterios para decidir cuándo reentrenar.

## Contenido

| Recurso | Archivos | Estado |
|---|---|---|
| Tarea 5, identificación de desplazamientos con Evidently | [índice](entregables/Tarea%205/README.md) · [enunciado](entregables/Tarea%205/plantilla/enunciado.md) · [balance](entregables/Tarea%205/balance.md) · [paso a paso](entregables/Tarea%205/resuelto/paso_a_paso.md) · [notebook explicado](entregables/Tarea%205/resuelto/M6U5_Tarea_5_Explicado.ipynb) · [guía en PDF](entregables/Tarea%205/resuelto/Tarea5_Guia_de_estudio.pdf) | Resuelta · calificación sin confirmar |
| Diapositivas y apuntes | `material/` | Por cargar |

## Lo esencial de la unidad

| Tipo de desplazamiento | Qué cambia | Cómo se detecta | Qué exige |
|---|---|---|---|
| De entradas | La distribución de las variables de entrada | Comparando cada columna con la población de referencia | Puede no exigir nada, si la relación se mantiene |
| De la etiqueta | La distribución de lo que se quiere predecir | Comparando la variable objetivo | Revisar la calibración y los umbrales |
| Del concepto | La relación entre entradas y objetivo | Solo se ve en el desempeño, cuando se conoce el resultado real | Reentrenar |

El punto que la unidad deja claro es que los controles sobre los datos de entrada no bastan: el desplazamiento del concepto los pasa todos sin levantar una sola alarma.

Esta unidad es la base teórica del monitoreo que se implementó en la Fase 4 del proyecto aplicado, en el repositorio `prediccion-depositos-bancarios`.
