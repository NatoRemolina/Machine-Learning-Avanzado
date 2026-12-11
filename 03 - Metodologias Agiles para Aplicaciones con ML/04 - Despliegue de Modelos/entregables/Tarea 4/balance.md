# Tarea 4 — Balance de la versión resuelta

Balance del [notebook resuelto](resuelto/M6U4_Tarea_4_Resuelto.ipynb) que se envió a UNCode.

> **Alcance.** La plantilla sin resolver no se archivó, así que este balance no compara celda por celda. Describe lo que se escribió dentro de los bloques marcados para el estudiante y lo contrasta con las salidas esperadas del enunciado.

## 1. En una línea

**Se resolvieron los 6 puntos calificados con 15 líneas de código.** El resultado fue **6 de 6 pruebas en 100** y un **envío oficial con 100 %**. El punto 7, opcional, quedó preparado pero sin publicar.

| | Valor |
|---|---:|
| Celdas | 99 |
| Celdas de código | 42 |
| Celdas de código ejecutadas | 37 |
| Puntos calificados resueltos | 6 de 6 |
| Punto opcional | Script escrito; sin subir a GitHub ni desplegar |

## 2. Lo que se escribió en cada punto

| Punto | Celda | Líneas | Qué se escribió |
|---|---|---:|---|
| 1 | 15 · `get_xy` | 2 | Seleccionar `d1` a `d5` por nombre y `d6`, y convertir ambos a NumPy con `to_numpy` |
| 2 | 28 · repositorio | 5 | Crear `stocks` y entrar en ella con `os`, solo si no se está ya dentro, y ejecutar `git init` |
| 3 | 42 · `train_model` | 2 | Crear una `SVR` con sus valores por defecto y entrenarla |
| 4 | 51 · `save_model` | 1 | `joblib.dump(model, path)` |
| 5 | 62 · `ApiInput` | 1 | `features: List[float]` |
| 5 | 63 · `ApiOutput` | 1 | `forecast: float` |
| 6 | 76 · `predict` | 3 | Cargar el modelo, predecir sobre una matriz de una fila y envolver el resultado en `ApiOutput` |
| | **Total** | **15** | |
| 7, opcional | 84 · `main.py` | — | Script de FastAPI completo, con el modelo cargado al iniciar y la ruta `/predict` |

## 3. Lo que se dejó tal cual

| Celda | Qué pasó |
|---|---|
| 26 · identidad de Git | Conserva los valores de ejemplo del enunciado. No afectó nada, porque en el notebook no se hizo ningún commit |
| 27 · limpieza de `stocks` | Quedó comentada; no hizo falta |
| 87 y 88 · archivos de configuración | Se ejecutaron y generaron `requirements.txt` y `.python-version` |
| 90 · comandos de GitHub | Vacía: el punto opcional no se publicó |
| 92 y 93 · URL y prueba de la API | Sin ejecutar, por la misma razón |

## 4. Salida esperada frente a salida obtenida

| Punto | Salida esperada | Salida obtenida | Lectura |
|---|---|---|---|
| Datos | Tabla con `d1` a `d6` | Igual | ✅ |
| 1 | `34949.00878930474` | Igual | ✅ |
| 1 | `(1000, 5)` y `(1000,)` | Igual | ✅ |
| 2 | `stocks` | `stocks` | ✅ |
| 2 | `On branch main`, `No commits yet` | Igual | ✅ |
| 3 | `0.9804584510787114` | Igual, con todos los decimales | ✅ |
| 4 | `total 28K` y `28K model.joblib` | Igual | ✅ |
| 5 | `ApiInput(features=[1.1, 2.2, 3.3])` | Igual | ✅ |
| 5 | `ApiOutput(forecast=4.5)` | Igual | ✅ |
| 6 | `ApiOutput(forecast=9.756829361821138)` | Igual, con todos los decimales | ✅ |
| 6 | `ApiOutput(forecast=9.756832944562642)` | Igual, con todos los decimales | ✅ |
| 7 | `{"forecast": 9.756829361821138}` | Sin ejecutar | Punto opcional, no publicado |

## 5. Lo que no estaba explícito y hubo que decidir

| Decisión | Qué decía el enunciado | Qué se hizo | Por qué |
|---|---|---|---|
| **Cómo elegir las características** | La pista sugiere `drop` | Nombrar las cinco columnas | Deja explícito qué entra al modelo y en qué orden; si el archivo trajera una columna nueva, no entraría por accidente |
| **Cómo entrar al repositorio** | Las pistas sugieren `mkdir` y `%cd` | `os.makedirs` y `os.chdir`, con una condición previa | La condición evita crear `stocks/stocks` si la celda se ejecuta dos veces |
| **Hiperparámetros de la `SVR`** | No los menciona | Los valores por defecto | Son los que reproducen el valor esperado |
| **Forma de la entrada al predecir** | Recibe una lista | `[data.features]`, una lista dentro de otra | scikit-learn espera una matriz: una fila por caso |
| **Tipo del pronóstico** | `forecast` es `float` | `float(pred[0])` | `predict` devuelve un arreglo de NumPy; se extrae el primer valor y se convierte a un número de Python |
| **Dónde cargar el modelo** | En `predict`, desde `model.joblib` | Dentro de la función en el punto 6; al iniciar el servicio en `main.py` | El punto 6 lo pide así. En un servicio real, cargarlo en cada petición sería lento |

## 6. Cómo quedó ejecutado el notebook

- **Ejecución en Google Colab** con Python 3.13.18, FastAPI 0.165.0, scikit-learn 1.6.1, NumPy 2.4.6 y joblib 1.6.0.
- **Los contadores van del 3 al 41.** Hay un par de saltos al inicio: la instalación del calificador y la función `get_xy` se ejecutaron más de una vez.
- **Cinco celdas de código sin ejecutar:** la descarga del calificador, que conserva su resultado de una ejecución anterior, la limpieza comentada y las tres del punto opcional.
- **Archivos que quedaron en `stocks`:** `model.joblib`, `main.py`, `requirements.txt` y `.python-version`. El repositorio no tiene commits.

## 7. Balance final

| Aspecto | Estado |
|---|---|
| Puntos calificados | 6 de 6 |
| Pruebas | 6 de 6 en 100 |
| Envío oficial | ✅ **100 %**, «Grading succeeded» |
| Punto opcional | Script listo; falta subirlo a GitHub y desplegarlo en Railway |
| Plantilla original | No archivada; el [enunciado](plantilla/enunciado.md) se reconstruyó del notebook resuelto |
| Documentación de la solución | ✅ [paso a paso](resuelto/paso_a_paso.md), [notebook explicado](resuelto/M6U4_Tarea_4_Explicado.ipynb) y [guía de estudio](resuelto/Tarea4_Guia_de_estudio.pdf) |
