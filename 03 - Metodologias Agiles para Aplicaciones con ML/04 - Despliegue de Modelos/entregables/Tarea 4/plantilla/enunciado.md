# Tarea 4 — Despliegue de modelos · Enunciado

| | |
|---|---|
| **Módulo** | Metodologías Ágiles, MLDS 6 · Unidad 4: Despliegue de modelos |
| **Notebook** | La plantilla sin resolver no se archivó. Este enunciado se reconstruye a partir del [notebook resuelto](../resuelto/M6U4_Tarea_4_Resuelto.ipynb), cuyos textos de enunciado no se modificaron |
| **Calificación** | Automática en **UNCode** · [página de la tarea](https://uncode.unal.edu.co/course/MAPEDDACML-GroupMLDS-6-2026-2/da44bcac-7362-47d5-a7f0-111ec73cbe75) |
| **Fecha límite** | 10 de diciembre de 2026 |
| **Entorno de referencia** | Google Colab · Python 3.13 · scikit-learn 1.6.1 o 1.9.1, con los mismos resultados esperados |
| **Estructura** | 99 celdas, 42 de código y 57 de texto · 6 puntos calificados y 1 opcional · 6 pruebas y envío final |

## 1. De qué trata la tarea

Se recorre el camino **de un modelo entrenado a un servicio que responde predicciones**: entrenar, guardar el modelo en un archivo, definir el formato de entrada y de salida de una API, y escribir la función que une todo. El paso final, publicar la API en internet, es opcional.

| Dato | Valor |
|---|---|
| **Conjunto de datos** | `stocks.parquet`: valor de las acciones de la empresa ABC durante seis días consecutivos |
| **Tamaño** | 1.000 filas y 6 columnas, `d1` a `d6` |
| **Objetivo** | Predecir el valor del sexto día, `d6`, a partir de los cinco anteriores |
| **Modelo** | Máquina de soporte vectorial para regresión, `SVR` |
| **Herramientas** | scikit-learn, joblib, Pydantic, FastAPI y Git |

## 2. Flujo

```mermaid
flowchart LR
    A[stocks.parquet] --> B[get_xy]
    B --> C[train_model]
    C --> D[save_model]
    D --> E[model.joblib]
    F[ApiInput] --> G[predict]
    E --> G
    G --> H[ApiOutput]
    G -. opcional .-> I[main.py con FastAPI]
    I -. opcional .-> J[GitHub y Railway]
```

## 3. Puntos calificados

| Punto | Qué se escribe | Qué pide | Cómo se verifica |
|---|---|---|---|
| 1 | `get_xy(df)` | Separar las características `d1` a `d5` de la etiqueta `d6`, ambas como arreglos de NumPy | Suma de características 34949,0088; formas `(1000, 5)` y `(1000,)` |
| 2 | Celda de comandos | Crear el repositorio `stocks`, ubicarse dentro e inicializarlo con Git | Carpeta actual `stocks`; `git status` responde «No commits yet» en la rama `main` |
| 3 | `train_model(features, labels)` | Devolver una `SVR` ya entrenada | `model.score` de 0,9804584510787114 |
| 4 | `save_model(model, path)` | Guardar el modelo en la ruta indicada | `ls -sh` muestra `model.joblib` con 28K |
| 5 | Clases `ApiInput` y `ApiOutput` | `ApiInput` con el atributo `features` de tipo `List[float]`; `ApiOutput` con el atributo `forecast` de tipo `float` | Las dos instancias de ejemplo se muestran con sus valores |
| 6 | `predict(data)` | Recibir un `ApiInput`, cargar el modelo de `model.joblib` y devolver un `ApiOutput` | Pronósticos 9,756829361821138 y 9,756832944562642 |
| 7, opcional | `main.py`, comandos de Git y URL | Completar el script de FastAPI, subirlo a GitHub y desplegarlo en Railway | La API publicada responde `{"forecast": 9.756829361821138}` |

**Celdas que ya vienen completas:** instalación del calificador y de FastAPI, carga de los datos, identidad de Git, las celdas de prueba, las celdas obligatorias previas a cada evaluación, la generación de `requirements.txt` y `.python-version`, y las celdas `grader.run_test` y `grader.submit_task`.

## 4. Conceptos clave

- **Persistencia del modelo:** guardar en un archivo el modelo ya entrenado, para usarlo después sin volver a entrenar. `joblib` es el formato habitual para modelos de scikit-learn.
- **Contrato de una API:** las clases de entrada y de salida declaran qué datos recibe el servicio y qué devuelve. Pydantic valida que lo recibido cumpla ese formato.
- **`BaseModel`:** clase de Pydantic de la que heredan los modelos de datos. Los atributos se declaran con anotaciones de tipo.
- **FastAPI:** convierte una función de Python en un punto de acceso web. El decorador `@app.post("/predict")` publica la función en esa ruta.
- **Versiones fijadas en el despliegue:** un modelo guardado debe cargarse con las mismas versiones de scikit-learn, NumPy y joblib con las que se entrenó. Por eso `requirements.txt` las fija.

## 5. Detalles y advertencias del enunciado

- **Ejecutar en Colab, no en el computador propio:** la celda de identidad usa la opción `--global` de Git, que en un equipo personal cambia la identidad de todos los repositorios.
- **Cambio de carpeta:** después del punto 2, todo el notebook trabaja dentro de `stocks`. Ahí quedan `model.joblib`, `main.py`, `requirements.txt` y `.python-version`.
- **Celdas obligatorias antes de evaluar:** los puntos 2, 4 y 5 tienen una celda que guarda en variables lo que el calificador revisa. Hay que ejecutarlas antes de `run_test`.
- **El punto 1 admite dos caminos:** la pista sugiere `drop` para excluir la columna objetivo; también sirve seleccionar las cinco columnas por nombre.
- **El punto 6 carga el modelo dentro de la función,** porque así lo pide el enunciado. En el script `main.py` del punto opcional se carga una sola vez, al iniciar el servicio.
- **Los dos ejemplos del punto 6 dan casi el mismo pronóstico,** 9,7568, aunque sus entradas son muy distintas. No es un error; la explicación está en el paso a paso.
- **`ApiInput` no valida la cantidad de valores:** el ejemplo del punto 5 crea una entrada con solo tres características y es aceptada.
- **El punto 7 no se califica:** `submit_task` solo ejecuta las pruebas 1_1 a 6_1. Railway, además, exige cuentas de GitHub con cierta antigüedad.
- **Token de GitHub:** si se desarrolla el punto opcional, el token no debe quedar escrito en una celda.
- **Título:** el notebook se titula «Taller 4», aunque en la plataforma es la Tarea 4.
