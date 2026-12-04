# Tarea 2 — Herramientas y utilidades · Enunciado

| | |
|---|---|
| **Módulo** | Metodologías Ágiles, MLDS 6 · Unidad 2: Estructura estandarizada, herramientas y utilidades |
| **Notebook** | [M6U2_Tarea_2.ipynb](M6U2_Tarea_2.ipynb), plantilla original sin resolver |
| **Calificación** | Automática en **UNCode** · [página de la tarea](https://uncode.unal.edu.co/course/MAPEDDACML-GroupMLDS-6-2026-2/2a1a8b37-5b6a-4891-88f4-fecd1a015e57) |
| **Fecha límite** | 26 de noviembre de 2026 |
| **Entorno de referencia** | Google Colab · MLflow 3.6.0 · DVC y scikit-learn en su última versión |
| **Estructura** | 105 celdas, 41 de código y 64 de texto · 4 celdas de comandos y 2 funciones calificadas · 6 pruebas y envío final |

## 1. De qué trata la tarea

Se arma, paso a paso, **un proyecto de ML versionado de extremo a extremo** con las tres herramientas de la unidad. Cada una versiona una cosa distinta:

| Herramienta | Qué versiona | Qué se hace en la tarea |
|---|---|---|
| **Git** | El código y los punteros a los datos | Crear el repositorio `myrepo` y hacer un commit |
| **DVC** | Los datos | Inicializarlo, registrar `children_age.parquet` y dejar su puntero `.dvc` en Git |
| **MLflow** | Los experimentos, las métricas y los modelos | Crear el experimento `children`, entrenar una regresión lineal y registrarla en una ejecución llamada `linear` |

El conjunto de datos relaciona la edad de niños y niñas, columna `age`, con su estatura, columna `height`.

## 2. Flujo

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

## 3. Puntos calificados

| Punto | Qué se escribe | Qué pide | Qué trae la plantilla | Cómo se verifica |
|---|---|---|---|---|
| 1 | Celda de comandos | Crear la carpeta `myrepo`, entrar en ella e inicializar Git | `...` | El directorio actual termina en `myrepo` y `git status` responde «No commits yet» en la rama `main` |
| 2.1 | Celda de comandos | Crear la carpeta `data` e inicializar DVC | `...` | `ls -a` muestra `data`, `.dvc`, `.dvcignore` y `.git` |
| 2.2 | Celda de comandos | Descargar el parquet en `data`, registrarlo con DVC y hacer un commit con el mensaje exacto `Versión inicial del conjunto de datos` | `...` | `data` contiene el parquet, su archivo `.dvc` y un `.gitignore`; el último commit tiene ese mensaje |
| 3.1 | Asignación de `exp_id` | Crear el experimento `children` con los artefactos en `mlruns` | Un `try` con `exp_id = ...` | Nombre `children` y ruta de artefactos terminada en `mlruns` |
| 3.2 | `linear_reg(df)` | Entrenar una regresión lineal de `height` según `age` y devolver el modelo y su R² | `model = ...` y `score = ...` | Coeficiente 7,9984, intercepto 50,0862 y R² 0,9432 |
| 3.3 | `mlflow_run(df, exp)` | Crear una ejecución `linear` en el experimento, registrar el modelo como `model` y la métrica como `score`, y devolver la ejecución ya cerrada | `run = ...` | Nombre de la ejecución `linear` y un modelo registrado llamado `model` |

**Celdas que ya vienen completas:** instalación del calificador y de las herramientas, identidad de Git, arranque del servidor de MLflow, túnel con ngrok, las celdas de prueba y las celdas `grader.run_test` y `grader.submit_task`.

## 4. Conceptos clave

- **Git y DVC se reparten el trabajo:** el archivo de datos queda fuera de Git, anotado en `data/.gitignore`, y lo que se versiona en Git es el puntero `children_age.parquet.dvc`, que guarda la huella del archivo.
- **Orden obligatorio:** `dvc init` necesita un repositorio de Git ya creado, y `dvc add` necesita DVC ya inicializado.
- **`%cd` frente a `!cd`:** `!cd` cambia de carpeta solo dentro de un proceso que termina enseguida; `%cd` cambia la carpeta del notebook.
- **Experimento y ejecución en MLflow:** un experimento agrupa ejecuciones; cada ejecución guarda parámetros, métricas y modelos.
- **Modelos en MLflow 3:** se guardan como *logged models* asociados a la ejecución y se registran con `mlflow.sklearn.log_model`, indicando el nombre con el parámetro `name`.
- **R² con `score`:** en esta tarea se mide sobre los mismos datos de entrenamiento; no hay partición de prueba.

## 5. Detalles y advertencias del enunciado

- **Ejecutar en Colab, no en el computador propio:** la celda de identidad usa `git config --global`, que en un equipo personal sobrescribe el nombre y el correo de Git de todos los repositorios. La plantilla también usa `apt install` y `google.colab`.
- **Token de ngrok:** va en los *secrets* de Colab con el nombre `ngrok_token`. No debe escribirse en una celda, porque quedaría guardado en el notebook.
- **El experimento se crea una sola vez:** si la celda del punto 3.1 se ejecuta dos veces, MLflow rechaza el nombre repetido y `exp_id` queda sin valor. Las pruebas usan `get_experiment_by_name`, así que no dependen de `exp_id`.
- **Celdas previas a cada evaluación:** antes de `run_test` hay una celda marcada como obligatoria que guarda en una variable lo que el calificador revisa, por ejemplo `current_directory` o `dvc_directory`.
- **Dónde corre el servidor de MLflow:** se lanza desde la carpeta actual, que ya es `myrepo`. Allí quedan `tracking.db`, `mlruns` y `mlflow_server.log`, sin seguimiento de Git.
- **Dos ejecuciones `linear`:** las celdas de prueba del punto 3.3 llaman a `mlflow_run` dos veces, así que el experimento termina con más de una ejecución del mismo nombre. Es lo esperado.
- **Salida de `git status`:** tras `dvc init`, DVC deja archivos preparados para commit; la salida «nothing to commit» solo aplica justo después del punto 1.
- **Título:** el notebook se titula «Taller 2», aunque en la plataforma es la Tarea 2.
- **Versiones:** solo MLflow está fijado; DVC y scikit-learn se instalan en su versión más reciente.
- **Créditos:** solo figura un asistente docente, Juan Sebastián Lara Ramírez.
