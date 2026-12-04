# Tarea 3 — Ciclo de vida de ciencia de datos · Paso a paso

| | |
|---|---|
| **Módulo** | Metodologías Ágiles, MLDS 6 · Unidad 3: Ciclo de vida de ciencia de datos |
| **Archivos** | [plantilla](../plantilla/M6U3_Tarea_3.ipynb) · [notebook resuelto](M6U3_Tarea_3_Resuelto.ipynb) · [versión explicada celda por celda](M6U3_Tarea_3_Explicado.ipynb) · [guía de estudio en PDF](Tarea3_Guia_de_estudio.pdf) · [balance](../balance.md) |
| **Calificación** | Automática en **UNCode** · [página de la tarea](https://uncode.unal.edu.co/course/MAPEDDACML-GroupMLDS-6-2026-2/3d8b6db7-f72a-499e-936d-6a8fce546b0d) |
| **Resultado** | ✅ **100 %**: las 6 pruebas en 100 y envío «Grading succeeded» |
| **Entorno de ejecución** | Google Colab · Python 3.13.18 · MLflow 3.6.0 · Optuna 5.1.0 · scikit-learn 1.6.1 · XGBoost 2.1.4 |
| **Estructura** | 85 celdas · 5 funciones calificadas y 1 celda añadida · 6 pruebas y envío final |

## 1. De qué trata la tarea

Se recorre el ciclo completo de un modelo, con una herramienta por etapa:

| Etapa | Herramienta | Función | Resultado |
|---|---|---|---|
| Entrenar | XGBoost | `train_model` | Un clasificador con tres hiperparámetros |
| Evaluar | scikit-learn | `eval_model` | F1 en prueba |
| Registrar cada intento | MLflow | `mlflow_run` | Una ejecución con hiperparámetros, métrica y modelo |
| Buscar los mejores hiperparámetros | Optuna | `objective` | 30 intentos; el mejor F1 es **1,0** |
| Versionar el ganador | Registro de modelos de MLflow | Celda de registro y `load_model` | Modelo `xgboost`, versión 1 |

**Los datos** son 1.000 puntos en dos círculos concéntricos, generados con `make_circles`. Como un círculo está dentro del otro, ninguna recta separa las clases. Se dividen en 700 puntos de entrenamiento y 300 de prueba.

## 2. Flujo de la solución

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

Cada función se apoya en la anterior: `mlflow_run` llama a `train_model` y `eval_model`, y `objective` llama a `mlflow_run`.

## 3. Preparación, celdas 0 a 31

1. **Conexión a UNCode:** se crea el objeto `grader` para la tarea «Tarea 3: Ciclo de vida de ciencia de datos».
2. **Instalación:** `mlflow==3.6.0`, `optuna`, `xgboost==2.1.4` y `scikit-learn==1.6.1`. Las versiones de XGBoost y scikit-learn están fijadas para que los valores coincidan con los esperados.
3. **Datos:** `make_circles(n_samples=1000, noise=0.1, factor=0.5, random_state=0)`. `factor` es la relación entre el radio interno y el externo; `noise` agrega ruido a la posición de cada punto.
4. **Servidor de MLflow** en `127.0.0.1:5000` y experimento `circles`, con identificador 1.
5. **ngrok:** no se configuró el secreto y la celda terminó en `SecretNotFoundError`. Solo sirve para ver el tablero en el navegador; no afecta la tarea.
6. **Partición:** 70 % para entrenar y 30 % para probar, con semilla 0.

---

## 4. Punto 1 · Entrenamiento · `train_model`

**Qué pide:** devolver un modelo de XGBoost entrenado con los hiperparámetros recibidos.

**Qué se hizo:**
```python
def train_model(features, labels, max_depth, n_estimators, learning_rate, random_state):
    model = XGBClassifier(
        max_depth=max_depth,
        n_estimators=n_estimators,
        learning_rate=learning_rate,
        random_state=random_state
    )
    model.fit(features, labels)
    return model
```

| Parte del código | Qué hace |
|---|---|
| `XGBClassifier(...)` | Crea un clasificador de árboles potenciados |
| `max_depth` | Profundidad máxima de cada árbol: qué tan complejo puede ser |
| `n_estimators` | Número de árboles que se suman |
| `learning_rate` | Cuánto aporta cada árbol al resultado |
| `random_state` | Semilla, para que el entrenamiento sea reproducible |
| `model.fit(features, labels)` | Entrena con los datos recibidos |

**Ojo:** dentro de la función se usan `features` y `labels`, que son sus parámetros. En el notebook existen variables globales con esos mismos nombres y contienen los 1.000 puntos; la función debe trabajar con lo que recibe.

**Resultado:** con profundidad 2, 10 árboles y tasa 0,0001, el accuracy en prueba es **0,4833**. No es un error: con una tasa tan baja y tan pocos árboles, el modelo casi no se mueve de su punto de partida.

---

## 5. Punto 2 · Evaluación · `eval_model`

**Qué pide:** devolver el F1 de un modelo sobre los datos recibidos.

**Qué se hizo:**
```python
def eval_model(model, features, labels):
    y_pred = model.predict(features)
    score = f1_score(labels, y_pred)
    return score
```

| Parte del código | Qué hace |
|---|---|
| `model.predict(features)` | Obtiene la clase predicha de cada punto |
| `f1_score(labels, y_pred)` | Compara las etiquetas reales con las predichas |

**Ojo:** el orden es etiquetas reales primero y predicciones después.

**Resultado:** con profundidad 4, 100 árboles y tasa 0,001, el F1 es **0,9770**, idéntico al esperado.

---

## 6. Punto 3 · Ejecución en MLflow · `mlflow_run`

**Qué pide:** crear una ejecución en el experimento, entrenar, evaluar y registrar el modelo, los hiperparámetros y la métrica. Devolver la ejecución y el F1.

**Qué se hizo:**
```python
def mlflow_run(features_train, labels_train, features_test, labels_test,
               max_depth, n_estimators, learning_rate, random_state, exp, run_name):
    import mlflow.xgboost
    with mlflow.start_run(experiment_id=exp, run_name=run_name) as run:
        model = train_model(
            features_train, labels_train,
            max_depth, n_estimators, learning_rate, random_state
        )
        score = eval_model(model, features_test, labels_test)
        mlflow.log_params({
            "max_depth": max_depth,
            "n_estimators": n_estimators,
            "learning_rate": learning_rate,
            "random_state": random_state
        })
        mlflow.log_metric("f1_score", score)
        mlflow.xgboost.log_model(model, name="model")
    return run, score
```

| Parte del código | Qué hace |
|---|---|
| `import mlflow.xgboost` | Carga el módulo que guarda modelos de XGBoost; dentro de la función para no depender de otra celda |
| `mlflow.start_run(experiment_id=exp, run_name=run_name)` | Abre una ejecución con ese nombre en el experimento |
| `with ... as run:` | Mantiene la ejecución activa en el bloque y la cierra al salir |
| `train_model(features_train, labels_train, ...)` | Entrena con la partición de entrenamiento |
| `eval_model(model, features_test, labels_test)` | Evalúa con la partición de prueba |
| `mlflow.log_params({...})` | Registra los tres hiperparámetros y la semilla |
| `mlflow.log_metric("f1_score", score)` | Registra la métrica |
| `mlflow.xgboost.log_model(model, name="model")` | Guarda el modelo como *logged model* asociado a la ejecución |

**Por qué `with`:** la pista sugiere terminar con `mlflow.end_run()`. El bloque `with` hace lo mismo de forma automática y además cierra la ejecución aunque ocurra un error en medio.

**Resultado:** nombre `test_case`, modelos registrados `['model']` y F1 0,9770.

---

## 7. Punto 4 · Optimización de hiperparámetros · `objective`

**Qué pide:** la función objetivo de Optuna, que propone los hiperparámetros, registra el intento en MLflow y devuelve el F1.

**Qué se hizo:**
```python
def objective(trial):
    max_depth = trial.suggest_int("max_depth", 2, 10)
    n_estimators = trial.suggest_int("n_estimators", 25, 200)
    learning_rate = trial.suggest_float("learning_rate", 1e-6, 1, log=True)
    run, score = mlflow_run(
        features_train=features_train, labels_train=labels_train,
        features_test=features_test, labels_test=labels_test,
        max_depth=max_depth, n_estimators=n_estimators, learning_rate=learning_rate,
        random_state=0, exp=exp, run_name="optuna"
    )
    return score
```

| Parte del código | Qué hace |
|---|---|
| `trial.suggest_int("max_depth", 2, 10)` | Pide a Optuna un entero entre 2 y 10 |
| `trial.suggest_int("n_estimators", 25, 200)` | Pide un entero entre 25 y 200 |
| `trial.suggest_float("learning_rate", 1e-6, 1, log=True)` | Pide un decimal entre 0,000001 y 1, repartido por órdenes de magnitud |
| `mlflow_run(..., run_name="optuna")` | Entrena, evalúa y registra el intento |
| `return score` | Devuelve el F1, que el estudio busca maximizar |

**Por qué `log=True`:** sin la escala logarítmica, el 90 % de los intentos caería entre 0,1 y 1, y casi ninguno exploraría las tasas pequeñas.

**Cómo se usa:** la plantilla crea el estudio con `direction="maximize"` y ejecuta `study.optimize(func=objective, n_trials=30)`. Aquí la función sí usa variables globales, `features_train`, `exp` y las demás, porque Optuna solo le entrega el objeto `trial`.

**Resultado de los 30 intentos:**

| Grupo de intentos | Cuántos | Tasa de aprendizaje | F1 |
|---|---:|---|---|
| Clasificación perfecta | 8 | 0,24 a 0,85 | 1,0 |
| Muy buenos | 15 | 0,0005 a 0,76 | 0,987 a 0,997 |
| Intermedios | 2 | 0,0002 y 0,0009, con profundidad 8 y 3 | 0,974 |
| Flojo | 1 | 0,00017 | 0,881 |
| Fallidos | 4 | 0,000005 a 0,0002 | 0,0 |

- **La tasa de aprendizaje manda.** Todos los intentos con tasa mayor a 0,2 superan 0,99; los cuatro fallidos tienen las tasas más bajas.
- **Por qué un F1 de 0:** con una tasa diminuta, la suma de los árboles no alcanza a mover las predicciones y el modelo asigna todos los puntos a la misma clase. Si esa clase es la 0, no hay ningún acierto de la clase positiva y el F1 es 0.
- **Optuna aprende:** los primeros intentos recorren todo el rango, incluidas las tasas diminutas; después la búsqueda se concentra en las tasas altas, donde ya vio buenos resultados. De los últimos 20 intentos, ninguno falla.

---

## 8. Punto 5 · Versionado del modelo

### La celda añadida: registrar el mejor modelo

El enunciado pide registrar el mejor modelo como `xgboost`, pero la plantilla no trae una celda para eso. Se añadió antes de `load_model`:

```python
best_run = mlflow.search_runs(
    experiment_ids=[exp],
    filter_string="tags.mlflow.runName = 'optuna'",
    order_by=["metrics.f1_score DESC"],
    max_results=1
)
best_run_id = best_run.iloc[0]["run_id"]

best_model = mlflow.search_logged_models(
    experiment_ids=[exp],
    filter_string=f"source_run_id = '{best_run_id}'",
    output_format="list"
)[0]

mv = mlflow.register_model(model_uri=f"models:/{best_model.model_id}", name="xgboost")
```

| Parte del código | Qué hace |
|---|---|
| `mlflow.search_runs(experiment_ids=[exp], ...)` | Consulta las ejecuciones del experimento y las devuelve como tabla |
| `filter_string="tags.mlflow.runName = 'optuna'"` | Deja solo las de la búsqueda; descarta `test_case` y las de UNCode |
| `order_by=["metrics.f1_score DESC"]` | Ordena de mayor a menor F1 |
| `max_results=1` | Se queda con la primera |
| `best_run.iloc[0]["run_id"]` | Identificador de la mejor ejecución |
| `mlflow.search_logged_models(... source_run_id ...)` | Busca el modelo que guardó esa ejecución |
| `mlflow.register_model(model_uri=..., name="xgboost")` | Lo inscribe en el registro; al ser el primero con ese nombre, queda como versión 1 |

**Por qué en una celda aparte:** cada registro crea una versión nueva. Dentro de `load_model`, cada llamada sumaría una versión y la 1 dejaría de ser la que se quiere. En una celda propia se ejecuta una sola vez.

**Resultado:** `Mejor run: aeeaa6e8… | f1_score: 1.0` y `Registrado: xgboost versión 1`.

### `load_model`

```python
def load_model():
    model = mlflow.pyfunc.load_model("models:/xgboost/1")
    return model
```

La ruta `models:/xgboost/1` se lee como nombre del modelo y número de versión. `pyfunc` devuelve una envoltura genérica con el método `predict`, igual para cualquier tipo de modelo.

**Resultado:** F1 de **1,0** sobre los 300 puntos de prueba.

**Un detalle del empate.** Ocho intentos lograron F1 de 1,0. Optuna reporta como mejor el intento 10, el primero en alcanzarlo. La consulta a MLflow devolvió la ejecución del intento 29, la más reciente de las empatadas, con profundidad 3, 166 árboles y tasa 0,47. Cualquiera de las ocho era igual de válida.

---

## 9. Resultado en UNCode

| Prueba | Qué revisa | Nota |
|---|---|---:|
| Test 1_1 | `train_model` | 100 |
| Test 2_1_1 y Test 2_1_2 | `eval_model` | 100 y 100 |
| Test 3_1_1 y Test 3_1_2 | `mlflow_run`; cada una crea dos ejecuciones `UNTest` | 100 y 100 |
| Test 5_1 | `load_model` | 100 |
| **Envío con `submit_task`** | Todas las anteriores | **100 %** |

## 10. Análisis del resultado

- **El modelo final es perfecto en la prueba,** pero ese número es optimista. Los hiperparámetros se eligieron mirando esa misma prueba 30 veces, así que la prueba dejó de ser un conjunto que el modelo nunca vio.
- **Cómo se haría bien:** con tres particiones. Entrenamiento para ajustar, validación para que Optuna compare intentos, y prueba para medir una sola vez al final. O con validación cruzada dentro de `objective`.
- **El problema es fácil para un modelo de árboles.** Dos círculos con poco ruido se separan con pocos cortes; por eso 23 de los 30 intentos superan 0,98.
- **39 ejecuciones quedaron en MLflow:** 1 de prueba, 30 de la búsqueda y 8 del calificador. Filtrar por nombre de ejecución fue lo que evitó registrar por error un modelo de prueba.

## 11. Qué beneficio se le saca a MLflow

La tarea deja 39 ejecuciones registradas y un modelo versionado. Eso sirve para más que obtener la nota.

### Lo que se puede aprovechar ya, con este experimento

| Beneficio | Cómo se ve en esta tarea |
|---|---|
| **Entender qué hiperparámetros importan** | Al comparar las 30 ejecuciones `optuna`, la tasa de aprendizaje domina: con tasas menores a 0,0003 el F1 cae hasta 0, y con tasas mayores a 0,2 todas superan 0,99. La profundidad y el número de árboles influyen mucho menos |
| **Elegir con criterio y no solo por la métrica** | Ocho ejecuciones empatan con F1 de 1,0. Entre ellas, la del intento 27 usa profundidad 3 y solo 49 árboles; la que quedó registrada, del intento 29, usa 166. Con el mismo desempeño, el modelo más pequeño es más rápido y más barato de servir |
| **Desconfiar de un resultado demasiado bueno** | Un F1 de 1,0 sobre 300 puntos, elegido entre 30 intentos que miraron esa misma prueba, es optimista. Como las 30 ejecuciones y sus modelos están guardados, se pueden volver a evaluar con otra partición o con validación cruzada sin reentrenar a ciegas |
| **Reproducir y auditar** | Cada ejecución guarda los hiperparámetros, la semilla y el modelo. Dentro de un mes se puede regenerar el mismo modelo o explicar por qué se eligió |

En el tablero de MLflow, al seleccionar las ejecuciones `optuna` y pulsar **Compare**, estos patrones se ven en las vistas de coordenadas paralelas, dispersión y contorno. El tablero se abre con el túnel de ngrok, que en esta tarea es opcional.

### El valor en un proyecto real

| Beneficio | Qué significa |
|---|---|
| **El registro de modelos como contrato** | `models:/xgboost/1` es una dirección estable. El código que consume el modelo, sea una API, un proceso nocturno o un tablero, carga esa ruta sin saber cómo se entrenó |
| **Cambiar de modelo sin tocar código** | A una versión se le asigna un alias, por ejemplo `champion`, y el consumidor carga `models:/xgboost@champion`. Cuando hay un modelo mejor, se registra como versión 2 y se mueve el alias |
| **Una sola fuente de verdad** | Si varias personas prueban enfoques distintos sobre el mismo experimento, cada resultado tiene una ejecución que lo respalda |
| **Trazabilidad** | En sectores regulados, como el financiero o el de salud, hay que poder demostrar con qué datos, parámetros y código se produjo el modelo que está en uso |
| **Despliegue directo** | Un modelo registrado se sirve con `mlflow models serve -m "models:/xgboost/1"`. El formato `pyfunc` hace que XGBoost, scikit-learn o PyTorch se consuman igual |
| **Base para el monitoreo** | La métrica guardada sirve de referencia para comparar el desempeño en producción y detectar cuándo el modelo se degrada |

### Dos mejoras concretas sobre lo que ya está hecho

**1. Registrar la firma del modelo.** Es lo que pide el aviso «Model logged without a signature and input example». Basta con pasar un ejemplo de entrada, y MLflow deduce la firma:

```python
mlflow.xgboost.log_model(model, name="model", input_example=features_train[:5])
```

Con la firma queda documentado qué entradas espera el modelo, y MLflow puede rechazar las que no cumplan ese formato.

**2. Evaluar con `mlflow.models.evaluate`.** En lugar de calcular solo el F1, esta función genera de una vez exactitud, precisión, exhaustividad, F1, área bajo la curva ROC, matriz de confusión y curvas, y las guarda como parte de la ejecución:

```python
import pandas as pd

datos_eval = pd.DataFrame(features_test, columns=["x1", "x2"])
datos_eval["label"] = labels_test

with mlflow.start_run(experiment_id=exp, run_name="evaluacion"):
    resultado = mlflow.models.evaluate(
        "models:/xgboost/1",
        datos_eval,
        targets="label",
        model_type="classifier",
    )
    print(resultado.metrics["f1_score"])
```

Estos dos fragmentos siguen la documentación oficial de MLflow, pero no se ejecutaron en la tarea: son la propuesta de mejora, no parte de la entrega.

### Cómo se aplica al proyecto aplicado

En la fase de modelamiento del proyecto de depósitos a término se usará este mismo esquema: una ejecución por modelo, con hiperparámetros, métricas y firma; la búsqueda comparando sobre validación y no sobre la prueba; y el modelo elegido registrado con un alias, para que el servicio web de la fase de despliegue lo cargue por nombre.

## 12. Lecciones

1. **Cada función se construye sobre la anterior.** Entrenar, evaluar, registrar y optimizar son capas del mismo flujo.
2. **Usar los parámetros de la función, no las variables globales.** Salvo en `objective`, que solo recibe el `trial`.
3. **Registrar todo en cada intento.** Sin los hiperparámetros y la métrica en MLflow, no habría forma de saber después cuál fue el mejor.
4. **La escala logarítmica es para valores que cambian por órdenes de magnitud.**
5. **El registro de modelos se ejecuta una vez.** Repetirlo crea versiones nuevas.
6. **Filtrar antes de elegir.** El experimento mezcla ejecuciones de prueba con las de la búsqueda.
7. **Optimizar sobre la prueba infla el resultado.** Hace falta un conjunto de validación.
8. **Registrar no es solo guardar.** Las ejecuciones permiten comparar, elegir con criterio, reproducir y desplegar.
