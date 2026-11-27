# Tarea 2 — Herramientas y utilidades · Paso a paso

| | |
|---|---|
| **Módulo** | Metodologías Ágiles, MLDS 6 · Unidad 2: Estructura estandarizada, herramientas y utilidades |
| **Archivos** | [plantilla](../plantilla/M6U2_Tarea_2.ipynb) · [notebook resuelto](M6U2_Tarea_2_Resuelto.ipynb) · [versión explicada celda por celda](M6U2_Tarea_2_Explicado.ipynb) · [guía de estudio en PDF](Tarea2_Guia_de_estudio.pdf) · [balance](../balance.md) |
| **Calificación** | Automática en **UNCode** · [página de la tarea](https://uncode.unal.edu.co/course/MAPEDDACML-GroupMLDS-6-2026-2/2a1a8b37-5b6a-4891-88f4-fecd1a015e57) |
| **Resultado** | ✅ **100 %**: las 6 pruebas en 100 y envío «Grading succeeded» |
| **Entorno de ejecución** | Google Colab · Python 3.13.18 · MLflow 3.6.0 · scikit-learn 1.9.1 · DVC 3.67.1 |
| **Estructura** | 105 celdas · 4 celdas de comandos y 2 funciones calificadas · 6 pruebas y envío final |

## 1. De qué trata la tarea

Se arma un proyecto de ML **versionado de extremo a extremo**. Cada herramienta guarda la historia de una cosa distinta:

| Herramienta | Qué versiona | Dónde lo guarda | Resultado en la tarea |
|---|---|---|---|
| **Git** | Código y archivos pequeños de texto | Carpeta `.git` | Repositorio `myrepo` con un commit |
| **DVC** | Archivos de datos | Caché en `.dvc/cache`, y un puntero `.dvc` dentro de Git | `children_age.parquet` registrado |
| **MLflow** | Experimentos, métricas y modelos | Base `tracking.db` y carpeta `mlruns` | Experimento `children` con ejecuciones `linear` |

El modelo es mínimo a propósito: una regresión lineal que estima la estatura de un niño según su edad, con **R² de 0,943**.

## 2. Flujo de la solución

```mermaid
flowchart LR
    A[git init en myrepo] --> B[mkdir data y dvc init]
    B --> C[wget del parquet]
    C --> D[dvc add]
    D --> E[git commit]
    E --> F[Servidor de MLflow]
    F --> G[create_experiment children]
    G --> H[linear_reg]
    H --> I[mlflow_run]
```

El orden no es negociable: DVC necesita un repositorio de Git, `dvc add` necesita DVC inicializado y una ejecución de MLflow necesita un experimento.

## 3. Preparación, celdas 0 a 14

1. **Conexión a UNCode:** se crea el objeto `grader` para la tarea «Tarea 2: Herramientas y utilidades». La contraseña no queda guardada en el notebook.
2. **Instalación:** `dvc`, `dvc-gdrive`, `mlflow==3.6.0` con `sqlalchemy<2.1`, y los programas `tree` y `git`.
3. **Identidad de Git:** la celda 14 define con la opción `--global` el nombre y el correo que firmarán los commits, y con `init.defaultBranch main` hace que la rama inicial se llame `main`.

> **Ojo.** Esta celda es segura en Colab, que es una máquina temporal. En un computador propio, la opción `--global` cambia la identidad de Git de todos los repositorios.

---

## 4. Punto 1 · Inicialización del repositorio

**Qué pide:** crear la carpeta `myrepo`, entrar en ella e inicializar Git.

**Qué se hizo:**
```
!mkdir -p myrepo
%cd myrepo
!git init
```

| Parte del código | Qué hace |
|---|---|
| `!mkdir -p myrepo` | Crea la carpeta; con `-p` no falla si ya existe |
| `%cd myrepo` | Cambia la carpeta de trabajo **del notebook** |
| `!git init` | Crea la carpeta oculta `.git` y convierte `myrepo` en un repositorio |

**Por qué `%cd` y no `!cd`:** cada línea con `!` corre en un proceso aparte que termina enseguida, así que `!cd` cambiaría de carpeta solo para ese instante. `%cd` es una orden del propio notebook y su efecto permanece.

**Resultado:** `Initialized empty Git repository in /content/myrepo/.git/`. La prueba confirma el directorio `myrepo` y un `git status` con `On branch main` y `No commits yet`.

---

## 5. Punto 2 · Versionamiento de datos

### 2.1 Inicialización de DVC

**Qué pide:** crear la carpeta `data` e inicializar DVC.

**Qué se hizo:**
```
!mkdir -p data
!dvc init
```

`dvc init` crea la carpeta `.dvc`, con su configuración, y el archivo `.dvcignore`. Solo funciona dentro de un repositorio de Git, por eso va después del punto 1.

**Resultado:** `Initialized DVC repository.` y, al listar, `.  ..  data  .dvc  .dvcignore  .git`.

### 2.2 Descarga y registro del conjunto de datos

**Qué pide:** descargar el conjunto, registrarlo con DVC y hacer un commit con el mensaje `Versión inicial del conjunto de datos`.

**Qué se hizo:**
```
!wget -q -O data/children_age.parquet https://raw.githubusercontent.com/mindlab-unal/mlds6-datasets/main/u2/children_age.parquet
!dvc add data/children_age.parquet
!git add -A
!git commit -m "Versión inicial del conjunto de datos"
```

| Parte del código | Qué hace |
|---|---|
| `wget -q -O data/children_age.parquet <url>` | Descarga el archivo sin mostrar el progreso y lo guarda con ese nombre dentro de `data/` |
| `dvc add data/children_age.parquet` | Calcula la huella del archivo, lo copia a la caché de DVC, crea el puntero `children_age.parquet.dvc` y añade el parquet a `data/.gitignore` |
| `git add -A` | Prepara todos los archivos nuevos: el puntero, el `.gitignore` y la configuración de DVC |
| `git commit -m "..."` | Guarda la versión con el mensaje exacto que revisa la prueba |

**Qué queda en cada lugar:**

| Archivo | Lo sigue Git | Lo guarda DVC |
|---|---|---|
| `data/children_age.parquet`, los datos | No, está en `data/.gitignore` | Sí, en `.dvc/cache` |
| `data/children_age.parquet.dvc`, el puntero | Sí | — |
| `data/.gitignore` | Sí | — |
| `.dvc/config`, `.dvc/.gitignore` y `.dvcignore` | Sí | — |

**Resultado:** commit raíz `2cc7a34` con 5 archivos y 12 líneas. El conjunto tiene dos columnas, `age` y `height`:

| age | height |
|---:|---:|
| 7,50 | 91,38 |
| 6,56 | 111,51 |
| 7,56 | 116,72 |
| 12,90 | 146,28 |
| 10,62 | 144,64 |

---

## 6. Punto 3 · Modelamiento con MLflow

### Infraestructura que ya traía la plantilla

- **Servidor de MLflow:** se lanza en segundo plano en `127.0.0.1:5000`, con los metadatos en `sqlite:///tracking.db` y los artefactos en `mlruns`. La celda espera hasta que responda: «Servidor de MLflow listo».
- **ngrok:** publica el tablero en una URL externa para verlo desde el navegador. En esta ejecución no se configuró el secreto `ngrok_token`, la celda terminó en `SecretNotFoundError` y el túnel no se abrió. No afecta la calificación.
- **`mlflow.set_tracking_uri("http://127.0.0.1:5000")`:** indica a qué servidor se envían los registros.

### 3.1 Creación del experimento

**Qué pide:** crear el experimento `children` con los artefactos en `mlruns` y guardar su identificador en `exp_id`.

**Qué se hizo:**
```python
try:
    exp_id = mlflow.create_experiment(name="children", artifact_location="mlruns")
except:
    print("Revise que el código sea correcto, ...")
```

| Parte del código | Qué hace |
|---|---|
| `mlflow.create_experiment(...)` | Crea el experimento en el servidor y devuelve su identificador |
| `name="children"` | Nombre del experimento; debe ser único |
| `artifact_location="mlruns"` | Carpeta donde se guardarán los archivos de las ejecuciones |
| `try` y `except` | Venían en la plantilla: si el experimento ya existe, muestra un aviso en lugar de un error |

**Resultado:** nombre `children`, ruta de artefactos `mlruns` e identificador 1.

### 3.2 Entrenamiento del modelo · `linear_reg`

**Qué pide:** entrenar una regresión lineal de `height` según `age` y devolver el modelo y su R².

**Qué se hizo:**
```python
def linear_reg(df):
    X = df[["age"]]
    y = df["height"]
    model = LinearRegression().fit(X, y)
    score = model.score(X, y)
    return model, score
```

| Parte del código | Qué hace |
|---|---|
| `df[["age"]]` | Selecciona la edad con corchetes dobles: una tabla de una columna, que es lo que exige scikit-learn para las entradas |
| `df["height"]` | Selecciona la estatura como serie |
| `LinearRegression().fit(X, y)` | Crea y entrena el modelo en una línea |
| `model.score(X, y)` | Calcula R² sobre los mismos datos |

**Resultado:**

| Valor | Resultado | Lectura |
|---|---:|---|
| Coeficiente | 7,998 | Cada año de edad suma unos 8 centímetros |
| Intercepto | 50,086 | Estatura estimada a los 0 años, cercana a la talla de un recién nacido |
| R² | 0,943 | La edad explica el 94 % de la variación de la estatura |

El modelo queda como `estatura ≈ 50,09 + 8,00 × edad`.

### 3.3 Ejecución en MLflow · `mlflow_run`

**Qué pide:** crear una ejecución llamada `linear` en el experimento recibido, registrar el modelo como `model` y la métrica como `score`, y devolver la ejecución.

**Qué se hizo:**
```python
def mlflow_run(df, exp):
    import mlflow.sklearn
    model, score = linear_reg(df)
    with mlflow.start_run(experiment_id=exp, run_name="linear") as run:
        mlflow.sklearn.log_model(model, name="model")
        mlflow.log_metric("score", score)
    return run
```

| Parte del código | Qué hace |
|---|---|
| `import mlflow.sklearn` | Carga el módulo que sabe guardar modelos de scikit-learn; dentro de la función para que no dependa de otra celda |
| `linear_reg(df)` | Reutiliza el punto 3.2 para obtener el modelo y su R² |
| `mlflow.start_run(experiment_id=exp, run_name="linear")` | Abre una ejecución con ese nombre dentro del experimento |
| `with ... as run:` | Mantiene la ejecución activa dentro del bloque y la **cierra al salir** |
| `mlflow.sklearn.log_model(model, name="model")` | Guarda el modelo como *logged model* asociado a la ejecución |
| `mlflow.log_metric("score", score)` | Registra el R² con el nombre `score` |
| `return run` | Devuelve la ejecución, ya cerrada |

**Por qué `with`:** la pista sugiere llamar a `end_run`. El bloque `with` hace lo mismo de forma automática y además cierra la ejecución aunque ocurra un error en medio.

**Resultado:** nombre de la ejecución `linear` y modelos registrados `['model']`. Cada llamada crea una ejecución nueva: al terminar hay cuatro en el experimento.

**El aviso de MLflow.** Cada registro imprime «Model logged without a signature and input example». La *firma* describe qué columnas espera el modelo y qué devuelve. No es obligatoria y la tarea no la pide, pero en un proyecto real conviene añadirla:

```python
mlflow.sklearn.log_model(model, name="model", input_example=df[["age"]].head())
```

---

## 7. Resultado en UNCode

| Prueba | Qué revisa | Nota |
|---|---|---:|
| Test 1_1 | Directorio actual `myrepo` | 100 |
| Test 2_1 | Presencia de `data`, `.dvc`, `.dvcignore` y `.git` | 100 |
| Test 2_2 | Contenido de `data/` tras `dvc add` | 100 |
| Test 3_1 | Experimento `children` con artefactos en `mlruns` | 100 |
| Test 3_2 | Modelo y R² de `linear_reg` | 100 |
| Test 3_3 | Ejecución `linear` con el modelo `model` | 100 |
| **Envío con `submit_task`** | Todas las anteriores | **100 %** |

## 8. Lecciones

1. **Cada herramienta versiona una cosa.** Git el código, DVC los datos y MLflow los experimentos. El puntero `.dvc` es el puente entre Git y DVC.
2. **El orden importa.** `git init`, luego `dvc init`, luego `dvc add` y por último el commit.
3. **`%cd` cambia la carpeta del notebook; `!cd` no.**
4. **Los datos no entran a Git.** `dvc add` los excluye por sí solo con `data/.gitignore`.
5. **Un experimento se crea una vez; las ejecuciones se acumulan.** Por eso `create_experiment` va en un `try` y `mlflow_run` puede llamarse muchas veces.
6. **`with` es más seguro que `end_run`.** La ejecución se cierra siempre.
7. **Lo opcional puede fallar sin afectar la nota.** El túnel de ngrok no se abrió y las seis pruebas pasaron igual.
