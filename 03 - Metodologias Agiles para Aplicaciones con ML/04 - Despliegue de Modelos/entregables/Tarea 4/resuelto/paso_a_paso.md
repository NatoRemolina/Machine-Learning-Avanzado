# Tarea 4 — Despliegue de modelos · Paso a paso

| | |
|---|---|
| **Módulo** | Metodologías Ágiles, MLDS 6 · Unidad 4: Despliegue de modelos |
| **Archivos** | [enunciado](../plantilla/enunciado.md) · [notebook resuelto](M6U4_Tarea_4_Resuelto.ipynb) · [versión explicada celda por celda](M6U4_Tarea_4_Explicado.ipynb) · [guía de estudio en PDF](Tarea4_Guia_de_estudio.pdf) · [balance](../balance.md) |
| **Calificación** | Automática en **UNCode** · [página de la tarea](https://uncode.unal.edu.co/course/MAPEDDACML-GroupMLDS-6-2026-2/da44bcac-7362-47d5-a7f0-111ec73cbe75) |
| **Resultado** | ✅ **100 %**: las 6 pruebas en 100 y envío «Grading succeeded» |
| **Entorno de ejecución** | Google Colab · Python 3.13.18 · FastAPI 0.165.0 · scikit-learn 1.6.1 · NumPy 2.4.6 · joblib 1.6.0 |
| **Estructura** | 99 celdas · 6 puntos calificados y 1 opcional · 6 pruebas y envío final |

## 1. De qué trata la tarea

Un modelo que solo vive en un notebook no le sirve a nadie más. Esta tarea recorre los pasos para convertirlo en un **servicio** que otro programa pueda consultar:

| Paso | Punto | Qué queda |
|---|---|---|
| Preparar los datos | 1 · `get_xy` | Matriz de 1.000 × 5 y vector de 1.000 valores |
| Tener dónde versionar el servicio | 2 · repositorio | Carpeta `stocks` con Git inicializado |
| Entrenar | 3 · `train_model` | Una `SVR` con R² de 0,980 |
| Guardar el modelo | 4 · `save_model` | Archivo `model.joblib` de 28K |
| Definir el contrato | 5 · `ApiInput` y `ApiOutput` | Formato de la entrada y de la salida |
| Unir todo | 6 · `predict` | De una entrada válida a un pronóstico |
| Publicar, opcional | 7 · `main.py` | Script de FastAPI listo; sin desplegar |

**Los datos** son el valor de las acciones de la empresa ABC durante seis días. Con los cinco primeros, `d1` a `d5`, se predice el sexto, `d6`.

## 2. Flujo de la solución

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
```

## 3. Preparación, celdas 0 a 13

1. **Conexión a UNCode:** se crea el objeto `grader` para la tarea «Tarea 4: Despliegue de modelos».
2. **Instalación:** FastAPI ya venía instalado en Colab, en la versión 0.165.0.
3. **Librerías:** `joblib` para guardar el modelo, `SVR` como modelo, `BaseModel` de Pydantic y `List` para las clases de la API.
4. **Datos:** `stocks.parquet`, con 1.000 filas y las columnas `d1` a `d6`. Los cinco primeros días tienen media cercana a 7; el sexto, a 9,8.

---

## 4. Punto 1 · Selección de datos · `get_xy`

**Qué pide:** separar las características de la etiqueta, ambas como arreglos de NumPy.

**Qué se hizo:**
```python
def get_xy(df):
    features = df[["d1", "d2", "d3", "d4", "d5"]].to_numpy()
    labels = df["d6"].to_numpy()
    return features, labels
```

| Parte del código | Qué hace |
|---|---|
| `df[["d1", "d2", "d3", "d4", "d5"]]` | Selecciona las cinco columnas de entrada, en ese orden |
| `df["d6"]` | Selecciona la columna objetivo como serie |
| `.to_numpy()` | Convierte a arreglo de NumPy, que es lo que pide el enunciado |

**Por qué nombrar las columnas:** la pista sugiere usar `drop` para quitar `d6`. Nombrarlas deja explícito qué entra al modelo y en qué orden. Ese orden importa después: la API recibirá una lista de cinco números y el modelo los interpretará como `d1` a `d5`.

**Resultado:** suma de características 34949,0088, y formas `(1000, 5)` y `(1000,)`.

---

## 5. Punto 2 · Creación del repositorio

**Qué pide:** crear el repositorio `stocks`, ubicarse dentro e inicializarlo con Git.

**Qué se hizo:**
```python
import os
if os.path.basename(os.getcwd()) != "stocks":
    os.makedirs("stocks", exist_ok=True)
    os.chdir("stocks")
!git init
```

| Parte del código | Qué hace |
|---|---|
| `os.path.basename(os.getcwd())` | Nombre de la carpeta actual |
| `if ... != "stocks":` | Solo crea y entra si todavía no se está dentro |
| `os.makedirs("stocks", exist_ok=True)` | Crea la carpeta; no falla si ya existe |
| `os.chdir("stocks")` | Cambia la carpeta de trabajo del notebook |
| `!git init` | Convierte la carpeta en un repositorio |

**Por qué la condición:** las pistas sugieren `mkdir` y `%cd`. Con esos dos comandos, ejecutar la celda por segunda vez crearía `stocks/stocks` y dejaría al notebook en la carpeta equivocada. La condición hace que la celda se pueda repetir sin efecto.

**Por qué `os.chdir` y no `!cd`:** `os.chdir` cambia la carpeta del proceso de Python, igual que `%cd`. En cambio `!cd` corre en un proceso aparte que termina enseguida.

**Resultado:** `Initialized empty Git repository in /content/stocks/.git/`. La carpeta actual es `stocks` y `git status` responde `On branch main` y `No commits yet`.

**Consecuencia:** desde aquí todo se guarda dentro de `stocks`, que es lo que se quiere: el modelo y el script del servicio quedan juntos, listos para versionarse.

---

## 6. Punto 3 · Modelamiento · `train_model`

**Qué pide:** devolver una máquina de soporte vectorial para regresión ya entrenada.

**Qué se hizo:**
```python
def train_model(features, labels):
    model = SVR()
    model.fit(features, labels)
    return model
```

| Parte del código | Qué hace |
|---|---|
| `SVR()` | Crea el modelo con sus valores por defecto: núcleo RBF, `C` de 1,0 y `epsilon` de 0,1 |
| `model.fit(features, labels)` | Lo entrena con los 1.000 casos |

**Resultado:** `model.score` de **0,9804584510787114**, idéntico al esperado. Es el R² sobre los mismos datos de entrenamiento.

---

## 7. Punto 4 · Persistencia del modelo · `save_model`

**Qué pide:** guardar un modelo entrenado en la ruta indicada.

**Qué se hizo:**
```python
def save_model(model, path):
    joblib.dump(model, path)
```

`joblib.dump` escribe el objeto completo en un archivo: el modelo con todo lo que aprendió. Después, `joblib.load` lo recupera sin volver a entrenar.

**Resultado:** `model.joblib` de 28K dentro de `stocks`.

**Por qué importa:** entrenar y predecir pasan a ser dos momentos separados. El entrenamiento ocurre una vez; el servicio solo carga el archivo.

---

## 8. Punto 5 · Estructuración de la API · `ApiInput` y `ApiOutput`

**Qué pide:** dos clases que representen la entrada y la salida de la API.

**Qué se hizo:**
```python
class ApiInput(BaseModel):
    features: List[float]

class ApiOutput(BaseModel):
    forecast: float
```

| Parte del código | Qué hace |
|---|---|
| `class ApiInput(BaseModel)` | Hereda de Pydantic, que valida los datos al crear el objeto |
| `features: List[float]` | La entrada debe traer una lista de números decimales llamada `features` |
| `forecast: float` | La salida trae un número decimal llamado `forecast` |

**Qué aporta Pydantic:** si llega texto donde debe ir un número, rechaza la entrada con un mensaje claro antes de que toque el modelo. FastAPI usa estas mismas clases para generar la documentación del servicio.

**Resultado:** `ApiInput(features=[1.1, 2.2, 3.3])` y `ApiOutput(forecast=4.5)`.

---

## 9. Punto 6 · Función de la API · `predict`

**Qué pide:** recibir un `ApiInput`, cargar el modelo guardado en `model.joblib` y devolver un `ApiOutput`.

**Qué se hizo:**
```python
def predict(data: ApiInput) -> ApiOutput:
    model = joblib.load("model.joblib")
    pred = model.predict([data.features])
    prediction = ApiOutput(forecast=float(pred[0]))
    return prediction
```

| Parte del código | Qué hace |
|---|---|
| `joblib.load("model.joblib")` | Recupera el modelo guardado en el punto 4 |
| `[data.features]` | Envuelve la lista en otra lista: una matriz de una fila y cinco columnas |
| `model.predict(...)` | Devuelve un arreglo con un pronóstico por fila |
| `float(pred[0])` | Toma el único valor y lo convierte de número de NumPy a número de Python |
| `ApiOutput(forecast=...)` | Lo entrega en el formato de salida |

**Por qué los corchetes dobles:** scikit-learn espera una matriz, con una fila por caso. Una lista simple de cinco números se interpretaría como cinco casos de una sola característica y produciría un error.

**Resultado:**

| Entrada | Pronóstico |
|---|---:|
| `[1.1, 2.2, 3.3, 3.2, 0.9]` | 9,756829361821138 |
| `[52.6, 5.4, 1.85, 9.62, 3.2]` | 9,756832944562642 |

---

## 10. Punto 7, opcional · Despliegue

**Qué se hizo:** se completó el script del servicio y se generaron los archivos de configuración. No se subió a GitHub ni se desplegó en Railway.

```python
app = FastAPI()
model = joblib.load("model.joblib")

@app.post("/predict")
async def predict(data: ApiInput) -> ApiOutput:
    pred = model.predict([data.features])
    return ApiOutput(forecast=float(pred[0]))
```

| Parte del código | Qué hace |
|---|---|
| `app = FastAPI()` | Crea la aplicación web |
| `model = joblib.load("model.joblib")` | Carga el modelo **una sola vez**, al iniciar el servicio |
| `@app.post("/predict")` | Publica la función en la ruta `/predict`, con el método POST |
| `data: ApiInput` | FastAPI convierte y valida el cuerpo de la petición con esa clase |
| `-> ApiOutput` | La respuesta se entrega con ese formato |

**Diferencia con el punto 6:** allá el modelo se carga dentro de la función, en cada llamada, porque así lo pide el enunciado. En el servicio se carga al arrancar, que es lo correcto: leer el archivo en cada petición sería lento.

**Archivos de configuración generados:**

| Archivo | Contenido | Para qué |
|---|---|---|
| `requirements.txt` | `scikit-learn==1.6.1`, `numpy==2.4.6`, `joblib==1.6.0`, `fastapi` y `uvicorn` | Instala en el servidor las mismas versiones con las que se entrenó |
| `.python-version` | `3.13` | Indica al servidor qué versión de Python usar |

**Para terminarlo** faltaría hacer el commit de esos cuatro archivos, subirlos a un repositorio de GitHub, conectar ese repositorio en Railway y pegar la URL que entrega en la celda 92.

---

## 11. Resultado en UNCode

| Prueba | Qué revisa | Nota |
|---|---|---:|
| Test 1_1 | `get_xy` | 100 |
| Test 2_1 | Carpeta actual `stocks` | 100 |
| Test 3_1 | `train_model` | 100 |
| Test 4_1 | Archivo `model.joblib` guardado | 100 |
| Test 5_1 | `ApiInput` y `ApiOutput` | 100 |
| Test 6_1 | `predict` | 100 |
| **Envío con `submit_task`** | Todas las anteriores | **100 %** |

## 12. Análisis del resultado

Los datos de esta sección se obtuvieron volviendo a entrenar el mismo modelo sobre `stocks.parquet`.

**Por qué dos entradas tan distintas dan el mismo pronóstico.** Las dos entradas de prueba del punto 6 están muy lejos de los datos de entrenamiento, que van de 3,7 a 11,1. El modelo usa un núcleo RBF, que predice sumando la influencia de los casos conocidos cercanos. Si la entrada no se parece a ninguno, esas influencias se anulan y solo queda el término independiente del modelo, que vale **9,7568**. Ese es exactamente el número que devuelve en ambos casos.

| Entrada | Dentro del rango de los datos | Pronóstico |
|---|---|---:|
| `[1.1, 2.2, 3.3, 3.2, 0.9]` | No | 9,7568 |
| `[52.6, 5.4, 1.85, 9.62, 3.2]` | No | 9,7568 |
| Primera fila del conjunto | Sí | 10,2231; el valor real es 10,0943 |

**La lección para el despliegue:** el modelo no avisa cuando le preguntan algo que no conoce. Responde con seguridad un valor por defecto. Un servicio real debería comprobar que la entrada está dentro del rango de los datos de entrenamiento.

**Otras observaciones**

- **El R² de 0,980 es optimista:** se midió sobre los mismos datos con los que se entrenó. Con validación cruzada de 5 pliegues, baja a 0,956.
- **Un modelo más simple generaliza mejor.** Una regresión lineal obtiene 0,979 en validación cruzada. Sus coeficientes revelan cómo se construyeron los datos: `d6` es aproximadamente 0,2 de `d1`, más 0,1 de `d2`, más 0,5 de `d3`, más 0,4 de `d4`, más 0,2 de `d5`.
- **El modelo guardado depende de las versiones.** Por eso `requirements.txt` fija scikit-learn, NumPy y joblib.

## 13. Cómo mejorarlo

**1. Exigir exactamente cinco valores.** Hoy `ApiInput` acepta una lista de cualquier tamaño: el ejemplo del punto 5 crea una con tres. Esa entrada pasaría la validación y fallaría después, dentro del modelo. Pydantic permite fijar el tamaño:

```python
from pydantic import BaseModel, Field

class ApiInput(BaseModel):
    features: List[float] = Field(min_length=5, max_length=5)
```

**2. Rechazar valores fuera de rango,** o al menos advertirlo en la respuesta, por la razón explicada arriba.

**3. Medir el modelo sobre datos que no vio,** con una partición de prueba o con validación cruzada.

**4. Comparar con un modelo más simple** antes de desplegar. Aquí una regresión lineal rinde mejor y es más fácil de explicar.

El fragmento de la mejora 1 sigue la documentación de Pydantic, pero no se ejecutó en la tarea: es una propuesta.

## 14. Cómo se aplica al proyecto aplicado

La Fase 4 del proyecto de depósitos a término es precisamente un despliegue, y el esquema es el mismo:

| En esta tarea | En el proyecto |
|---|---|
| `model.joblib` con una `SVR` | `modelo_final.joblib`, que contiene el flujo completo: extracción de características y modelo |
| `ApiInput` con una lista de cinco números | Una clase con las 20 variables del cliente, cada una con su tipo |
| `ApiOutput` con `forecast` | Una clase con la probabilidad de aceptación |
| `requirements.txt` con versiones fijadas | Las mismas dependencias del `pyproject.toml`, con versiones exactas |

## 15. Lecciones

1. **Entrenar y servir son dos momentos distintos.** El archivo del modelo es el puente entre ambos.
2. **El contrato va primero.** Las clases de entrada y salida dicen qué recibe y qué entrega el servicio, antes de escribir la lógica.
3. **El orden de las columnas es parte del contrato.** La lista de la API se interpreta en el mismo orden con que se entrenó.
4. **El modelo se carga una vez,** al iniciar el servicio, no en cada petición.
5. **Las versiones se fijan.** Un modelo guardado puede no cargar con otra versión de la librería.
6. **Validar el tipo no basta.** También hay que validar el tamaño y el rango de la entrada.
7. **Un modelo siempre responde algo.** Que devuelva un número no significa que sepa la respuesta.
