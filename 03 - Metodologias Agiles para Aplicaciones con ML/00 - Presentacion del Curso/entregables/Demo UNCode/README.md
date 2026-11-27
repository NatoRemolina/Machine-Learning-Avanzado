# Demo de UNCode · Client grader

| | |
|---|---|
| **Unidad** | Metodologías Ágiles, MLDS 6 · Unidad 0: Presentación del curso |
| **Notebook** | [Demo_UNCode_client_grader.ipynb](Demo_UNCode_client_grader.ipynb) |
| **Calificación** | Automática en UNCode · [página de la tarea](https://uncode.unal.edu.co/course/MAPEDDACML-GroupMLDS-6-2026-2/87eec118-817d-460e-b4ae-4a93409e6052) |
| **Estado** | Código completo; el archivo guardado no tiene salidas ni nota registrada |

## De qué trata

Es una actividad de demostración para aprender el flujo de las tareas de tipo *client grader*: el notebook se resuelve y se evalúa en el propio entorno, Colab o Jupyter local, y la nota queda guardada en UNCode.

## Funciones

| Ejercicio | Función | Qué pide | Solución |
|---|---|---|---|
| 1 | `sumar(x, y)` | Devolver la suma de dos números | `return x + y` |
| 2 | `coseno(x)` | Devolver el coseno de un valor con la librería `math` | `return math.cos(x)` |

## Cómo funciona el calificador

1. **Instalación:** `pip install rlxcrypt` y descarga de `session.pye`, el módulo cifrado del calificador.
2. **Sesión:** `session.LoginSequence(...)` pide usuario y contraseña de UNCode y abre la tarea indicada.
3. **Prueba por ejercicio:** `grader.run_test("<nombre del ejercicio>", globals())`.
4. **Envío:** `grader.submit_task(globals())` registra la calificación.

Es el mismo mecanismo de las tareas de los módulos de NLP y Deep Learning.
