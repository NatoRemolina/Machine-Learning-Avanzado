# Tarea 3 — Balance: plantilla frente a versión resuelta

Comparación celda por celda entre la [plantilla original](plantilla/M6U3_Tarea_3.ipynb) y el [notebook resuelto](resuelto/M6U3_Tarea_3_Resuelto.ipynb) que se envió a UNCode.

## 1. En una línea

**Cambiaron las 5 funciones calificadas y se añadió 1 celda nueva: 57 líneas en total.** El resultado fue **6 de 6 pruebas en 100** y un **envío oficial con 100 %**.

| | Plantilla | Resuelto |
|---|---:|---:|
| Celdas | 84 | **85** |
| Celdas de código | 33 | **34** |
| Celdas modificadas | — | **5** |
| Celdas añadidas | — | **1**, la que registra el mejor modelo |
| Celdas de código ejecutadas | 0 | 32 |

## 2. Lo que se escribió en cada punto

| Punto | Celda | Plantilla | Líneas | Qué se escribió |
|---|---|---|---:|---|
| 1 | 33 · `train_model` | `model = ...` | 7 | Crear el `XGBClassifier` con los cuatro argumentos recibidos y entrenarlo con `fit` |
| 2 | 44 · `eval_model` | `score = ...` | 2 | Predecir con `predict` y calcular `f1_score` |
| 3 | 54 · `mlflow_run` | `run = ...` y `score = ...` | 15 | Abrir la ejecución con `with`, entrenar, evaluar y registrar hiperparámetros, métrica y modelo |
| 4 | 64 · `objective` | `score = ...` | 15 | Tres sugerencias de Optuna y una llamada a `mlflow_run` con nombre `optuna` y semilla 0 |
| 5 | 71 · **celda nueva** | No existía | 17 | Buscar la mejor ejecución `optuna`, ubicar su modelo y registrarlo como `xgboost` |
| 5 | 72 · `load_model` | `model = ...` | 1 | Cargar `models:/xgboost/1` con `mlflow.pyfunc.load_model` |
| | | **Total** | **57** | |

En las cuatro primeras funciones cambió además la sangría de los parámetros en el encabezado, de 4 a 8 espacios. Es un cambio de formato sin efecto en el código.

## 3. Lo que se dejó tal cual y por qué

| Celda de la plantilla | Por qué no se tocó |
|---|---|
| Instalación con versiones fijadas de XGBoost y scikit-learn | Garantiza que los valores coincidan con los esperados |
| Generación de los datos con `make_circles` y semilla 0 | Fija los 1.000 puntos del problema |
| Partición con `test_size=0.3` y semilla 0 | Fija los 700 puntos de entrenamiento y los 300 de prueba |
| Servidor de MLflow y creación del experimento `circles` | Son la infraestructura del seguimiento |
| Celdas de ngrok | Solo publican el tablero en una URL externa; ver sección 6 |
| Creación del estudio de Optuna con 30 intentos | Es parte del enunciado |
| `run_test` y `submit_task` | Son el mecanismo de calificación |

## 4. Salida esperada frente a salida obtenida

| Punto | Salida esperada | Salida obtenida | Lectura |
|---|---|---|---|
| 1 | Hiperparámetros `2`, `10` y `0.0001` | Igual | ✅ |
| 1 | Accuracy `0.48333333333333334` | Igual, con todos los decimales | ✅ |
| 2 | F1 `0.9770491803278688` | Igual, con todos los decimales | ✅ |
| 3 | Nombre de la ejecución `test_case` | `test_case` | ✅ |
| 3 | Modelos registrados `['model']` | `['model']` | ✅ |
| 3 | F1 `0.9770491803278688` | Igual | ✅ |
| 4 | 30 intentos registrados como `optuna` | 30 intentos; el mejor F1 es 1,0 | ✅ |
| 5 | F1 cercano a 1; el ejemplo da `0.9871794871794872` | `1.0` | ✅ El enunciado advierte que el valor varía porque la búsqueda es aleatoria |

## 5. Lo que no estaba explícito y hubo que decidir

| Decisión | Qué decía el enunciado | Qué se hizo | Por qué |
|---|---|---|---|
| **Dónde registrar el mejor modelo** | «Deberá registrar el mejor modelo con el nombre `xgboost`», sin celda para hacerlo | Una celda nueva antes de `load_model` | Si el registro estuviera dentro de `load_model`, cada llamada crearía una versión nueva y la versión 1 dejaría de ser la mejor |
| **Entre qué ejecuciones elegir** | «El mejor modelo» | Solo las que se llaman `optuna` | El experimento también guarda las ejecuciones de prueba `test_case`, `UNTest_1` y `UNTest_2`, que no son parte de la búsqueda |
| **Nombre de la métrica** | La pista habla de ordenar por `score` | Se registró como `f1_score` | El enunciado no fija el nombre; lo que importa es usar el mismo al registrar y al ordenar, y así se hizo |
| **Cómo llegar del run al modelo** | No lo indica | `search_logged_models` filtrando por `source_run_id` | En MLflow 3 el modelo es un *logged model* con identificador propio, asociado a la ejecución |
| **Cierre de la ejecución** | La pista sugiere `mlflow.end_run()` | Bloque `with mlflow.start_run(...)` | Cierra la ejecución al salir, incluso si hay un error |
| **Qué hiperparámetros registrar** | «Los hiperparámetros» | Los tres del modelo y además la semilla | Con la semilla, la ejecución se puede reproducir exactamente |
| **Escala de la tasa de aprendizaje** | «Variaciones logarítmicas» | `suggest_float(..., log=True)` | Reparte los intentos por órdenes de magnitud entre 0,000001 y 1 |
| **Cómo cargar el modelo** | La pista sugiere `mlflow.pyfunc.load_model` | Ruta fija `models:/xgboost/1` | Nombre y versión son exactamente los que pide el enunciado |
| **Importación de `mlflow.xgboost`** | No la menciona | `import` dentro de `mlflow_run` | La función no depende de que otra celda lo haya importado |

## 6. Cómo quedó ejecutado el notebook resuelto

- **Ejecución en Google Colab** el 3 de diciembre de 2026, con Python 3.13.18, MLflow 3.6.0, Optuna 5.1.0, scikit-learn 1.6.1 y XGBoost 2.1.4.
- **Los contadores van del 1 al 39, con saltos.** Algunas celdas se ejecutaron más de una vez, entre ellas la de `load_model`. La celda de registro se ejecutó **una sola vez**, que es lo que importa: creó la versión 1.
- **ngrok no se configuró:** la celda que lee el secreto `ngrok_token` terminó en `SecretNotFoundError` y las dos siguientes no se ejecutaron. No afecta la nota; todas las pruebas usan el servidor local.
- **39 ejecuciones en MLflow:** 1 de `test_case`, 30 de `optuna` y 8 de las pruebas de UNCode, que crean ejecuciones `UNTest_1` y `UNTest_2`.
- **Ocho intentos empataron con F1 de 1,0.** Optuna reporta como mejor el intento 10, el primero en alcanzarlo. La celda de registro eligió la ejecución del intento 29, la más reciente de las empatadas. Ambos modelos clasifican sin errores los 300 puntos de prueba.
- **Aviso de MLflow:** «Model logged without a signature and input example». Es una recomendación, no un error.

## 7. Balance final

| Aspecto | Estado |
|---|---|
| Funciones completadas | 5 de 5 |
| Pruebas | 6 de 6 en 100 |
| Envío oficial | ✅ **100 %**, «Grading succeeded» |
| Fidelidad a la plantilla | Se modificaron las celdas calificadas y se añadió la celda de registro que el punto 5 necesita |
| Plantilla original | ✅ [archivada](plantilla/M6U3_Tarea_3.ipynb), con su [enunciado explicado](plantilla/enunciado.md) |
| Documentación de la solución | ✅ [paso a paso](resuelto/paso_a_paso.md), [notebook explicado](resuelto/M6U3_Tarea_3_Explicado.ipynb) y [guía de estudio](resuelto/Tarea3_Guia_de_estudio.pdf) |
