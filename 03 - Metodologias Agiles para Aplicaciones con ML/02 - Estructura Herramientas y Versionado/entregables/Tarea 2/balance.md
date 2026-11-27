# Tarea 2 — Balance: plantilla frente a versión resuelta

Comparación celda por celda entre la [plantilla original](plantilla/M6U2_Tarea_2.ipynb) y el [notebook resuelto](resuelto/M6U2_Tarea_2_Resuelto.ipynb) que se envió a UNCode.

## 1. En una línea

**Cambiaron 7 de las 105 celdas: la identidad de Git y los 6 puntos calificados, con 19 líneas nuevas.** El resultado fue **6 de 6 pruebas en 100** y un **envío oficial con 100 %**.

| | Plantilla | Resuelto |
|---|---:|---:|
| Celdas | 105 | 105 |
| Celdas de código | 41 | 41 |
| Celdas modificadas | — | **7** |
| Celdas añadidas o eliminadas | — | 0 |
| Celdas de código ejecutadas | 0 | 39 |

## 2. Lo que se escribió en cada punto

| Punto | Celda | Plantilla | Líneas | Qué se escribió |
|---|---|---|---:|---|
| Identidad | 14 | Correo y nombre de ejemplo | — | Se reemplazaron por los datos propios; no es un punto calificado |
| 1 | 20 | `...` | 3 | `mkdir -p myrepo`, `%cd myrepo` y `git init` |
| 2.1 | 33 | `...` | 2 | `mkdir -p data` y `dvc init` |
| 2.2 | 44 | `...` | 4 | `wget` del parquet hacia `data/`, `dvc add`, `git add -A` y `git commit` con el mensaje pedido |
| 3.1 | 72 | `exp_id = ...` | 1 | `mlflow.create_experiment` con nombre `children` y artefactos en `mlruns` |
| 3.2 | 81 | `model = ...` y `score = ...` | 4 | Separar `age` y `height`, entrenar la regresión y medir R² con `score` |
| 3.3 | 90 | `run = ...` | 5 | Reutilizar `linear_reg`, abrir la ejecución `linear` con `with`, registrar el modelo y la métrica |
| | | **Total** | **19** | |

Cuatro de los seis puntos son comandos de terminal y solo dos son funciones de Python: la tarea evalúa el manejo de las herramientas, no el modelo.

## 3. Lo que se dejó tal cual y por qué

| Celda de la plantilla | Por qué no se tocó |
|---|---|
| Instalación de `dvc`, `mlflow==3.6.0`, `tree` y `git` | Fijan el entorno en el que se probó la tarea |
| Celdas comentadas que borran `myrepo` y `data` | Solo sirven para repetir un punto; no hizo falta |
| Celdas previas a cada evaluación, como `current_directory` y `dvc_directory` | Guardan lo que el calificador revisa |
| Arranque del servidor de MLflow | Es la infraestructura del punto 3 |
| Celdas de ngrok | Solo publican el tablero en una URL externa; ver sección 6 |
| `run_test` y `submit_task` | Son el mecanismo de calificación |

## 4. Salida esperada frente a salida obtenida

| Punto | Salida esperada | Salida obtenida | Lectura |
|---|---|---|---|
| 1 | Directorio `myrepo` | `myrepo` | ✅ |
| 1 | `On branch main`, `No commits yet` | Igual | ✅ |
| 2.1 | `.  ..  data  .dvc  .dvcignore  .git` | Igual | ✅ |
| 2.2 | `children_age.parquet`, `children_age.parquet.dvc` y `.gitignore` en `data/` | Igual | ✅ |
| 2.2 | Último commit: `Versión inicial del conjunto de datos` | Igual; commit raíz `2cc7a34` con 5 archivos | ✅ |
| 3.1 | `children` y `mlruns` | Igual | ✅ |
| 3.2 | Coeficiente `[7.99838893]` | Igual | ✅ |
| 3.2 | Intercepto `50.08623865698938` | Igual, con todos los decimales | ✅ |
| 3.2 | R² `0.9431512177265906` | Igual, con todos los decimales | ✅ |
| 3.3 | Nombre de la ejecución `linear` | `linear` | ✅ |
| 3.3 | Modelos registrados `['model']` | `['model']` | ✅ |

## 5. Lo que no estaba explícito y hubo que decidir

| Decisión | Qué decía el enunciado | Qué se hizo | Por qué |
|---|---|---|---|
| **Crear carpetas** | Usar `mkdir` | `mkdir -p` | No falla si la carpeta ya existe, así la celda se puede repetir |
| **Destino de la descarga** | Descargar el conjunto | `wget -q -O data/children_age.parquet` | Deja el archivo directamente en `data/` y con el nombre exacto que revisa la prueba |
| **Qué entra al commit** | Crear un commit | `git add -A` | Incluye de una vez el puntero `.dvc`, el `data/.gitignore` y la configuración de DVC, que seguía sin confirmar |
| **Ruta de artefactos** | «Ubicada en la carpeta `mlruns`» | `artifact_location="mlruns"` | La prueba compara el último tramo de la ruta |
| **Forma de `X`** | Predecir `height` según `age` | `df[["age"]]`, con corchetes dobles | scikit-learn exige una tabla de dos dimensiones para las entradas |
| **Datos para medir R²** | No hay partición | Los mismos de entrenamiento | Es lo que reproduce el valor esperado |
| **Cierre de la ejecución** | La pista sugiere `end_run` | Bloque `with mlflow.start_run(...)` | El bloque cierra la ejecución al salir, incluso si hay un error |
| **Importación de `mlflow.sklearn`** | No la menciona | `import` dentro de la función | El calificador ejecuta la función aislada; así no depende de otra celda |
| **Entrenar dentro de `mlflow_run`** | Recibe solo datos y experimento | Llamar a `linear_reg(df)` | Reutiliza el punto 3.2 en lugar de repetir código |

## 6. Cómo quedó ejecutado el notebook resuelto

- **Una ejecución limpia de principio a fin:** los contadores van del 1 al 39 sin saltos, en Google Colab, el 26 de noviembre de 2026.
- **Entorno real:** Python 3.13.18, MLflow 3.6.0, scikit-learn 1.9.1 y DVC 3.67.1.
- **ngrok no se configuró:** la celda que lee el secreto `ngrok_token` terminó en `SecretNotFoundError` y las dos siguientes no se ejecutaron. No afecta la nota: el túnel solo sirve para abrir el tablero de MLflow en el navegador, y todas las pruebas usan el servidor local `127.0.0.1:5000`.
- **Cuatro ejecuciones `linear`:** las dos celdas de prueba del punto 3.3, la prueba de UNCode y el envío final llaman a `mlflow_run`, y cada llamada crea una ejecución nueva en el experimento 1.
- **Aviso de MLflow:** «Model logged without a signature and input example». Es una recomendación, no un error; ver el paso a paso.
- **Dato personal en el archivo:** la celda 14 conserva el correo y el usuario usados para la identidad de Git.

## 7. Balance final

| Aspecto | Estado |
|---|---|
| Puntos completados | 6 de 6 |
| Pruebas | 6 de 6 en 100 |
| Envío oficial | ✅ **100 %**, «Grading succeeded» |
| Fidelidad a la plantilla | Solo se modificaron la identidad de Git y las celdas calificadas |
| Plantilla original | ✅ [archivada](plantilla/M6U2_Tarea_2.ipynb), con su [enunciado explicado](plantilla/enunciado.md) |
| Documentación de la solución | ✅ [paso a paso](resuelto/paso_a_paso.md), [notebook explicado](resuelto/M6U2_Tarea_2_Explicado.ipynb) y [guía de estudio](resuelto/Tarea2_Guia_de_estudio.pdf) |
