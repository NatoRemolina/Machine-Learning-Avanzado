# Tarea 3 — Ciclo de vida de ciencia de datos · Enunciado

| | |
|---|---|
| **Módulo** | Metodologías Ágiles, MLDS 6 · Unidad 3: Ciclo de vida de ciencia de datos |
| **Notebook** | [M6U3_Tarea_3.ipynb](M6U3_Tarea_3.ipynb), plantilla original sin resolver |
| **Calificación** | Automática en **UNCode** · [página de la tarea](https://uncode.unal.edu.co/course/MAPEDDACML-GroupMLDS-6-2026-2/3d8b6db7-f72a-499e-936d-6a8fce546b0d) |
| **Fecha límite** | 3 de diciembre de 2026 |
| **Entorno de referencia** | Google Colab · MLflow 3.6.0 · XGBoost 2.1.4 · scikit-learn 1.6.1 · Optuna en su última versión |
| **Estructura** | 84 celdas, 33 de código y 51 de texto · 5 funciones calificadas · 6 pruebas y envío final |

## 1. De qué trata la tarea

Se recorre **el ciclo completo de un modelo**: entrenarlo, evaluarlo, registrar cada intento, buscar los mejores hiperparámetros y dejar versionado el ganador. Cada etapa se apoya en una herramienta:

| Etapa | Herramienta | Qué se hace |
|---|---|---|
| Entrenamiento | **XGBoost** | Un clasificador de árboles potenciados con tres hiperparámetros |
| Evaluación | **scikit-learn** | F1 sobre el conjunto de prueba |
| Seguimiento | **MLflow** | Una ejecución por modelo, con hiperparámetros, métrica y modelo registrados |
| Búsqueda de hiperparámetros | **Optuna** | 30 intentos que maximizan el F1 |
| Versionado | **Registro de modelos de MLflow** | El mejor modelo queda como `xgboost`, versión 1 |

**Los datos** son sintéticos: `make_circles` genera 1.000 puntos en dos círculos concéntricos, con dos características y una etiqueta binaria. Como un círculo está dentro del otro, **ninguna recta separa las clases**; hace falta un modelo no lineal. Se dividen en 700 puntos de entrenamiento y 300 de prueba.

## 2. Flujo

```mermaid
flowchart LR
    A[make_circles] --> B[train_test_split]
    B --> C[train_model]
    C --> D[eval_model]
    C --> E[mlflow_run]
    D --> E
    E --> F[objective]
    F --> G[study.optimize, 30 intentos]
    G --> H[Registrar el mejor como xgboost v1]
    H --> I[load_model]
```

La tarea es incremental: `mlflow_run` usa `train_model` y `eval_model`, `objective` usa `mlflow_run`, y `load_model` depende de que la búsqueda ya haya corrido.

## 3. Funciones

| Punto | Función | Qué pide | Qué trae la plantilla | Cómo se verifica |
|---|---|---|---|---|
| 1 | `train_model(features, labels, max_depth, n_estimators, learning_rate, random_state)` | Devolver un `XGBClassifier` entrenado con esos hiperparámetros | `model = ...` | Atributos 2, 10 y 0,0001; accuracy 0,4833 en prueba |
| 2 | `eval_model(model, features, labels)` | Devolver el F1 del modelo sobre los datos recibidos | `score = ...` | 0,9770 con profundidad 4, 100 árboles y tasa 0,001 |
| 3 | `mlflow_run(features_train, labels_train, features_test, labels_test, max_depth, n_estimators, learning_rate, random_state, exp, run_name)` | Crear una ejecución en el experimento, entrenar, evaluar y registrar modelo, hiperparámetros y métrica. Devolver la ejecución y el F1 | `run = ...` y `score = ...` | Nombre `test_case`, modelo registrado `['model']` y F1 0,9770 |
| 4 | `objective(trial)` | Función objetivo de Optuna: proponer los tres hiperparámetros, registrar el intento en MLflow y devolver el F1 | `score = ...` | No tiene prueba propia; se usa en `study.optimize` con 30 intentos |
| 5 | `load_model()` | Devolver el modelo versionado como `xgboost`, versión 1 | `model = ...` | F1 cercano a 1 sobre la prueba; el ejemplo da 0,9872 |

**Rangos de búsqueda del punto 4:**

| Hiperparámetro | Tipo | Rango |
|---|---|---|
| `max_depth` | Entero | 2 a 10 |
| `n_estimators` | Entero | 25 a 200 |
| `learning_rate` | Continuo, en escala logarítmica | 0,000001 a 1 |

En cada intento se usa el experimento de la variable `exp`, el nombre de ejecución `"optuna"` y la semilla 0.

**Celdas que ya vienen completas:** instalación del calificador y de las librerías, generación y gráfica de los datos, servidor de MLflow, túnel de ngrok, creación del experimento `circles`, partición de los datos, las celdas de prueba, la creación del estudio de Optuna y las celdas `grader.run_test` y `grader.submit_task`.

## 4. Conceptos clave

- **Potenciación de gradiente:** XGBoost suma árboles pequeños, y cada uno corrige los errores de los anteriores. `n_estimators` es cuántos árboles, `max_depth` qué tan complejos son y `learning_rate` cuánto aporta cada uno.
- **F1:** media armónica de precisión y exhaustividad. Se calcula con las predicciones de `predict` frente a las etiquetas reales.
- **Ejecución de MLflow:** guarda los hiperparámetros, las métricas y el modelo de un entrenamiento. En MLflow 3 el modelo queda como *logged model* asociado a la ejecución.
- **Optimización de hiperparámetros:** Optuna propone valores, recibe la métrica de cada intento y usa ese historial para proponer los siguientes.
- **Escala logarítmica:** para la tasa de aprendizaje interesa explorar por órdenes de magnitud, así que 0,0001 y 0,1 deben ser igual de probables que 0,001 y 1.
- **Registro de modelos:** da un nombre y un número de versión a un modelo ya guardado, para cargarlo después sin conocer la ejecución que lo produjo.

## 5. Detalles y advertencias del enunciado

- **El punto 5 tiene un paso sin celda propia.** Antes de `load_model` hay que registrar el mejor modelo con el nombre `xgboost`. La plantilla no trae una celda para eso: hay que añadirla o resolverlo dentro de la solución.
- **La versión debe ser la 1.** Cada registro con el mismo nombre crea una versión nueva. Si el registro se ejecuta dos veces, la segunda queda como versión 2 y la versión 1 sigue siendo la primera.
- **Cómo elegir el mejor:** la pista sugiere ordenar las ejecuciones de MLflow por la métrica. El enunciado no fija el nombre con el que se registra en el punto 3; lo que importa es usar el mismo nombre al registrar y al ordenar.
- **Nombre del modelo en la ejecución:** debe ser `model`, como indica la pista del punto 3 y verifica la celda de prueba.
- **El punto 4 no tiene `run_test`,** pero el punto 5 depende de él: sin la búsqueda no hay un mejor modelo que versionar.
- **Volver a ejecutar la búsqueda suma intentos.** El estudio se guarda en `hp.db` con `load_if_exists=True`, así que cada ejecución de la celda añade 30 intentos al mismo estudio y 30 ejecuciones a MLflow.
- **El resultado del punto 5 puede variar,** porque la búsqueda de Optuna es aleatoria. El enunciado lo advierte: debe ser cercano a 1.
- **Un modelo que casi no aprende:** en la primera prueba, con 10 árboles y tasa 0,0001, el accuracy es 0,4833. No es un error; con tan poco aporte por árbol el modelo apenas se mueve de su punto de partida.
- **Usar los parámetros de la función,** no las variables globales del notebook. Las funciones reciben `features` y `labels`, y en el notebook existen variables globales con esos mismos nombres.
- **Versiones fijadas:** XGBoost 2.1.4 y scikit-learn 1.6.1, para que los valores coincidan con los esperados. A diferencia de las tareas anteriores, aquí no se actualiza scikit-learn.
- **ngrok es opcional:** solo sirve para ver el tablero de MLflow en el navegador. Las pruebas usan el servidor local `127.0.0.1:5000`.
- **El experimento se puede crear varias veces sin error:** la celda lo busca por nombre y lo reutiliza si ya existe.
- **Título:** el notebook se titula «Taller 3», aunque en la plataforma es la Tarea 3.
- **Créditos:** solo figura un asistente docente, Juan Sebastián Lara Ramírez.
