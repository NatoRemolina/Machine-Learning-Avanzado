# Tarea 1 — Metodologías de Machine Learning · Enunciado

| | |
|---|---|
| **Módulo** | Metodologías Ágiles, MLDS 6 · Unidad 1: Metodologías de desarrollo de Machine Learning |
| **Notebook** | [M6U1_Tarea_1.ipynb](M6U1_Tarea_1.ipynb), plantilla original sin resolver |
| **Calificación** | Automática en **UNCode** · [página de la tarea](https://uncode.unal.edu.co/course/MAPEDDACML-GroupMLDS-6-2026-2/06d6b8bc-6a2a-4a3f-a1b2-0b007ea22d58) |
| **Fecha límite** | 19 de noviembre de 2026 |
| **Entorno de referencia** | Python 3.10.11 · scikit-learn 1.2.2 |
| **Estructura** | 99 celdas, 34 de código y 65 de texto · 7 funciones calificadas · 7 pruebas y envío final |

## 1. De qué trata la tarea

Se recorre **CRISP-DM de principio a fin** sobre un problema pequeño: estimar el precio de un celular a partir de sus características técnicas. Cada fase de la metodología se convierte en una o dos funciones, y la tarea es incremental: la salida de una función es la entrada de la siguiente.

| Dato | Valor |
|---|---|
| **Conjunto de datos** | *Mobile Phone Price*, de Kaggle, leído como `cellphone.parquet` |
| **Tamaño** | 407 celulares y 6 columnas |
| **Variable por predecir** | `Price ($)` |
| **Características** | `Brand`, `Storage `, `RAM `, `Screen Size (inches)` y `Battery Capacity (mAh)` |
| **Modelo** | Regresión lineal de scikit-learn |
| **Métricas** | R², error cuadrático medio y error absoluto medio |

## 2. Flujo

```mermaid
flowchart LR
    A[cellphone.parquet] --> B[endog_exog]
    B --> C[desc_var]
    B --> D[prep_endog]
    B --> E[prep_exog]
    D --> F[cross_val]
    E --> F
    F --> G[regression]
    G --> H[evaluate]
    F --> H
```

| Fase de CRISP-DM | Sección del notebook | Funciones |
|---|---|---|
| Entendimiento del negocio | 1 | Ninguna; es solo lectura |
| Entendimiento de los datos | 2 | `endog_exog`, `desc_var` |
| Preparación de los datos | 3 | `prep_endog`, `prep_exog` |
| Modelamiento | 4 | `cross_val`, `regression` |
| Evaluación | 5 | `evaluate` |

## 3. Funciones

| Punto | Función | Qué pide | Qué trae la plantilla | Cómo se verifica |
|---|---|---|---|---|
| 2.1 | `endog_exog(df)` | Separar la variable endógena, como `pd.Series`, de las exógenas, como `pd.DataFrame` | `endog, exog = ..., ...` | Formas `(407,)` y `(407, 5)` |
| 2.2 | `desc_var(df, col)` | Contar los valores únicos de una columna | `counts = ...` | Conteos de `Price ($)`, con 89 valores distintos, y de `Brand`, con 16 marcas |
| 3.1 | `prep_endog(endog)` | Dejar solo los dígitos del precio y convertirlo a `float` | `endog_p = ...` | Serie de 407 valores `float64`: 999.0, 1199.0, 899.0 … |
| 3.2 | `prep_exog(exog)` | Codificar la marca en *one-hot*, limpiar las columnas que mezclan letras y números, y devolver un arreglo `float` de NumPy | La importación de `OneHotEncoder` y `exog_p = ...` | Forma `(407, 20)` y media 240,6416 |
| 4.1 | `cross_val(exog, endog, p, random_state)` | Dividir en entrenamiento y prueba con proporción `p` y semilla | La importación de `train_test_split` y cuatro variables en `...` | Formas 284 y 123; medias del precio 413,12 y 397,21 |
| 4.2 | `regression(exog_train, endog_train)` | Devolver una regresión lineal **ya entrenada** | La importación de `LinearRegression` y `model = ...` | Media de coeficientes 21,9561 e intercepto −2009,9468 |
| 5.1 | `evaluate(model, exog_test, endog_test)` | Devolver R², MSE y MAE, en ese orden | La importación de las tres métricas y tres variables en `...` | 0,6920 · 25.160,89 · 110,49 |

**Celdas que ya vienen completas:** instalación del calificador, inicio de sesión en UNCode, librerías, carga del conjunto de datos, las celdas de prueba y las celdas `grader.run_test` y `grader.submit_task`.

## 4. Conceptos clave

- **CRISP-DM:** metodología de seis fases para proyectos de datos. La tarea cubre cinco; el despliegue queda fuera.
- **Variable endógena y exógenas:** la endógena es la que el modelo estima; las exógenas son las características que la explican.
- **Codificación *one-hot*:** convierte una variable categórica en una columna binaria por categoría. Aquí, 16 marcas dan 16 columnas, que sumadas a las 4 numéricas forman las 20 de la salida esperada.
- **Limpieza con expresiones regulares:** eliminar todo lo que no sea dígito, o dígito y punto decimal, antes de convertir a número.
- **Partición de entrenamiento y prueba:** con `p = 0.3` y `random_state = 0` quedan 284 y 123 filas.
- **Métricas de regresión:** R² mide la proporción de varianza explicada; MSE penaliza más los errores grandes; MAE se lee en las mismas unidades del precio.

## 5. Detalles y erratas del enunciado

- **Nombres de columnas con espacio al final:** `'Storage '` y `'RAM '`. Hay que escribirlos tal cual o seleccionar por posición.
- **Formato del precio:** unas filas traen el símbolo `$` y otras no, algunas usan coma de miles y varias terminan en un espacio, por ejemplo `699`, `$149 ` y `$1,299 `. Por eso la columna llega como texto.
- **Pantalla con dos números:** dos valores de `Screen Size (inches)` son `6.8 + 3.9` y `7.6 (unfolded)`. Borrar los caracteres que no son número no basta; hay que extraer el primero.
- **Almacenamiento y RAM:** la unidad aparece con y sin espacio, `128 GB` y `128GB`.
- **Encabezados repetidos:** las celdas de `prep_endog` y `prep_exog` dicen «FUNCIÓN CALIFICADA endog_exog». El nombre que cuenta es el de la definición.
- **`cross_val` no es validación cruzada:** el título del punto 4.1 la llama así, pero lo que se pide es una única partición con `train_test_split`.
- **Pistas del punto 4.1:** son las del punto 3.1, sobre expresiones regulares, y no aplican a la partición.
- **Punto 3.1:** la salida esperada muestra `display(endog_prep)`, pero la variable de la celda de prueba se llama `endog_p`.
- **Descripción de `Battery Capacity (mAh)`:** dice «capacidad de la memoria»; es la capacidad de la batería.
- **Texto de negocio:** menciona la cámara, el procesador y la fecha de lanzamiento, que no están en el conjunto de datos.
- **Versión de scikit-learn:** la celda `pip install -U scikit-learn` instala la versión más reciente, no la 1.2.2 de referencia.
- **Versión de pandas:** desde pandas 2, `value_counts` nombra la serie resultante `count`, así que el pie de la salida puede diferir del esperado sin que el resultado sea incorrecto.
- **Créditos:** solo figura un asistente docente, Juan Sebastián Lara Ramírez.
- **Tildes:** «endogena» y «exogena» aparecen sin tilde en todo el notebook.
