# Tarea 1 — Metodologías de Machine Learning · Paso a paso

| | |
|---|---|
| **Módulo** | Metodologías Ágiles, MLDS 6 · Unidad 1: Metodologías de desarrollo de Machine Learning |
| **Archivos** | [plantilla](../plantilla/M6U1_Tarea_1.ipynb) · [notebook resuelto](M6U1_Tarea_1_Resuelto.ipynb) · [versión explicada celda por celda](M6U1_Tarea_1_Explicado.ipynb) · [guía de estudio en PDF](Tarea1_Guia_de_estudio.pdf) · [balance](../balance.md) |
| **Calificación** | Automática en **UNCode** · [página de la tarea](https://uncode.unal.edu.co/course/MAPEDDACML-GroupMLDS-6-2026-2/06d6b8bc-6a2a-4a3f-a1b2-0b007ea22d58) |
| **Resultado** | Las 7 funciones reproducen todas las salidas esperadas. Nota de UNCode por confirmar: el notebook se guardó sin salidas |
| **Verificación** | Nueva ejecución del 26 de noviembre de 2026 · Python 3.14 · pandas 3.1.1 · NumPy 2.5.5 · scikit-learn 1.9.1 |
| **Estructura** | 99 celdas · 7 funciones calificadas · 7 pruebas y envío final |

## 1. De qué trata la tarea

Se predice el **precio de un celular** a partir de su marca, almacenamiento, memoria RAM, tamaño de pantalla y batería. El modelo es lo de menos: lo que se practica es **CRISP-DM**, la metodología que ordena un proyecto de datos en fases, y cada fase se convierte en una o dos funciones.

| Fase de CRISP-DM | Funciones | Resultado |
|---|---|---|
| Entendimiento del negocio | Ninguna | La variable de interés es el precio |
| Entendimiento de los datos | `endog_exog`, `desc_var` | 407 celulares, 16 marcas, 89 precios distintos escritos como texto |
| Preparación de los datos | `prep_endog`, `prep_exog` | Precio numérico y matriz de 407 × 20 |
| Modelamiento | `cross_val`, `regression` | 284 filas de entrenamiento, 123 de prueba y una regresión lineal |
| Evaluación | `evaluate` | **R² 0,692 · MAE 110,49 dólares** |

## 2. Flujo de la solución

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

## 3. Preparación, celdas 0 a 15

1. **Conexión a UNCode:** se instala `rlxcrypt`, se descarga `session.pye` y se crea el objeto `grader` para el curso `MAPEDDACML-GroupMLDS-6-2026-2`. La contraseña no queda guardada en el notebook.
2. **Librerías:** pandas, NumPy y scikit-learn. La celda `pip install -U scikit-learn` instala la versión más reciente.
3. **Datos:** `pd.read_parquet` lee `cellphone.parquet` desde el repositorio del curso. Son 407 filas y 6 columnas, sin valores faltantes.

Así llegan los datos:

| Columna | Tipo al cargar | Ejemplos | Problema |
|---|---|---|---|
| `Brand` | Texto | `Apple`, `Samsung` | Es categórica: hay que codificarla |
| `Storage ` | Texto | `128 GB`, `128GB` | Mezcla número y unidad, con y sin espacio |
| `RAM ` | Texto | `6 GB`, `5GB` | Igual |
| `Screen Size (inches)` | Texto | `6.1`, `6.8 + 3.9`, `7.6 (unfolded)` | Dos filas traen algo más que un número |
| `Battery Capacity (mAh)` | Entero | `3095` | Ninguno |
| `Price ($)` | Texto | `999`, `$799 `, `$1,299 ` | Símbolo, coma de miles y espacio final en parte de las filas |

---

## 4. Entendimiento de los datos

### 2.1 Variables endógena y exógenas · `endog_exog`

**Qué pide:** separar la variable que el modelo estima de las características que la explican.

**Qué se hizo:**
```python
def endog_exog(df):
    endog, exog = df["Price ($)"], df.drop(columns=["Price ($)"])
    return endog, exog
```

| Parte del código | Qué hace |
|---|---|
| `df["Price ($)"]` | Selecciona una columna con corchetes simples; devuelve una `pd.Series` |
| `df.drop(columns=["Price ($)"])` | Devuelve una copia del `DataFrame` sin esa columna |

**Por qué así:** el enunciado exige que la endógena sea una serie. Con corchetes dobles, `df[["Price ($)"]]`, se obtendría un `DataFrame` de una columna y la prueba fallaría.

**Resultado:** `endog` con forma `(407,)` y `exog` con forma `(407, 5)`.

### 2.2 Distribución de variables · `desc_var`

**Qué pide:** contar cuántas veces aparece cada valor de una columna.

**Qué se hizo:**
```python
def desc_var(df, col):
    counts = df[col].value_counts()
    return counts
```

**Qué revela:**
- **Precio:** 89 valores distintos escritos como texto, unos con `$` y otros sin él. Esto confirma que hay que limpiarlo antes de modelar.
- **Marca:** 16 marcas muy desbalanceadas. Samsung tiene 79 celulares, Xiaomi 67 y Oppo 56, mientras que Sony y CAT tienen uno solo.

---

## 5. Preparación de los datos

### 3.1 Variable endógena · `prep_endog`

**Qué pide:** dejar el precio como número de tipo `float`.

**Qué se hizo:**
```python
def prep_endog(endog):
    endog_p = endog.str.replace(r"[^0-9.]", "", regex=True).astype(float)
    return endog_p
```

| Parte del código | Qué hace |
|---|---|
| `endog.str.replace(..., regex=True)` | Aplica el reemplazo a cada texto de la serie |
| `[^0-9.]` | Coincide con cualquier carácter que **no** sea dígito ni punto |
| `""` | Lo sustituye por nada, es decir, lo borra |
| `.astype(float)` | Convierte el texto limpio en número decimal |

**Ejemplo:** `$1,299 ` pierde el símbolo, la coma y el espacio, queda `1299` y se convierte en `1299.0`.

**Resultado:** 407 precios entre 99 y 1.999 dólares, con media 408,31 y mediana 299.

### 3.2 Variables exógenas · `prep_exog`

**Qué pide:** codificar la marca en *one-hot*, limpiar las columnas que mezclan letras y números y devolver un arreglo `float` de NumPy.

**Qué se hizo:**
```python
from sklearn.preprocessing import OneHotEncoder
def prep_exog(exog):
    # One-hot de la marca
    brand = OneHotEncoder().fit_transform(exog[["Brand"]]).toarray()
    # Extraer el primer número de las columnas con mezcla de letras y números
    num = (
        exog.drop(columns=["Brand"])
        .astype(str)
        .apply(lambda s: s.str.extract(r"(\d+\.?\d*)")[0])
        .astype(float)
        .values
    )
    exog_p = np.hstack([brand, num]).astype(float)
    return exog_p
```

| Parte del código | Qué hace |
|---|---|
| `exog[["Brand"]]` | Pasa la marca como tabla de una columna, que es lo que exige el codificador |
| `OneHotEncoder().fit_transform(...)` | Aprende las 16 marcas y crea una columna binaria por cada una |
| `.toarray()` | Convierte la matriz dispersa del codificador en un arreglo normal |
| `exog.drop(columns=["Brand"])` | Deja las cuatro columnas restantes, sin tener que nombrarlas |
| `.astype(str)` | Las vuelve texto, incluida la batería, para tratarlas igual |
| `s.str.extract(r"(\d+\.?\d*)")[0]` | Toma el **primer número** de cada texto: dígitos, un punto opcional y más dígitos |
| `.astype(float).values` | Convierte a decimal y pasa de `DataFrame` a arreglo |
| `np.hstack([brand, num])` | Une los dos bloques: 16 columnas de marca y 4 numéricas |

**Por qué extraer y no borrar:** en la pantalla hay valores como `6.8 + 3.9`. Si se borrara todo lo que no es número, como en el precio, quedaría `6.83.9` y la conversión fallaría. Al extraer el primer número se obtiene 6.8.

| Texto original | Primer número |
|---|---:|
| `128 GB` y `128GB` | 128.0 |
| `6 GB` | 6.0 |
| `6.8 + 3.9` | 6.8 |
| `7.6 (unfolded)` | 7.6 |
| `3095` | 3095.0 |

**Resultado:** matriz de `(407, 20)` sin valores faltantes y con media 240,6416, idéntica a la esperada.

---

## 6. Modelamiento

### 4.1 Partición · `cross_val`

**Qué pide:** dividir los datos en entrenamiento y prueba con una proporción y una semilla.

**Qué se hizo:**
```python
from sklearn.model_selection import train_test_split
def cross_val(exog, endog, p, random_state):
    exog_train, exog_test, endog_train, endog_test = train_test_split(
        exog, endog, test_size=p, random_state=random_state
    )
    return exog_train, exog_test, endog_train, endog_test
```

| Parte del código | Qué hace |
|---|---|
| `test_size=p` | Fracción de filas que va a prueba; con 0,3 son 123 de 407 |
| `random_state=random_state` | Fija el barajado para que la partición sea siempre la misma |
| Orden de retorno | Exógenas de entrenamiento y prueba, luego endógena de entrenamiento y prueba |

**Resultado:** 284 filas de entrenamiento y 123 de prueba. El precio medio es 413,12 y 397,21 dólares, dos valores cercanos: la partición quedó equilibrada.

**Ojo:** el nombre `cross_val` sugiere validación cruzada, pero es una única partición.

### 4.2 Regresión lineal · `regression`

**Qué pide:** devolver un modelo de regresión lineal ya entrenado.

**Qué se hizo:**
```python
from sklearn.linear_model import LinearRegression
def regression(exog_train, endog_train):
    model = LinearRegression().fit(exog_train, endog_train)
    return model
```

`fit` devuelve el propio modelo, por eso crear y entrenar caben en una línea.

**Resultado:** media de coeficientes 21,9561 e intercepto −2.009,95. Los coeficientes de las variables numéricas se leen así:

| Variable | Coeficiente | Lectura |
|---|---:|---|
| Almacenamiento | 1,55 | Cada GB adicional suma 1,55 dólares |
| RAM | 46,76 | Cada GB adicional suma 46,76 dólares |
| Pantalla | 390,91 | Cada pulgada adicional suma 390,91 dólares |
| Batería | −0,09 | Cada mAh adicional resta 9 centavos |

Los coeficientes de las marcas se leen frente al promedio de todas ellas: Apple suma 358 dólares. El coeficiente más alto es el de Sony, 761, pero se apoya en un solo celular y no es fiable.

---

## 7. Evaluación · `evaluate`

**Qué pide:** devolver R², MSE y MAE sobre la prueba, en ese orden.

**Qué se hizo:**
```python
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
def evaluate(model, exog_test, endog_test):
    pred = model.predict(exog_test)
    r2 = r2_score(endog_test, pred)
    mse = mean_squared_error(endog_test, pred)
    mae = mean_absolute_error(endog_test, pred)
    return r2, mse, mae
```

| Parte del código | Qué hace |
|---|---|
| `model.predict(exog_test)` | Calcula el precio estimado de los 123 celulares de prueba |
| `r2_score(endog_test, pred)` | Proporción de la variación del precio que el modelo explica |
| `mean_squared_error(...)` | Promedio de los errores al cuadrado |
| `mean_absolute_error(...)` | Promedio de los errores en valor absoluto, en dólares |

**Ojo:** en las tres métricas el valor real va primero y la predicción después. En R² el orden cambia el resultado.

**Resultado:**

| Métrica | Valor | Lectura |
|---|---:|---|
| R² | 0,692 | El modelo explica el 69 % de la variación del precio en la prueba |
| MSE | 25.160,89 | Su raíz es 158,62 dólares |
| MAE | 110,49 | En promedio, la predicción se desvía 110 dólares |

## 8. Análisis del resultado

- **Frente a no tener modelo:** predecir siempre el precio medio del entrenamiento da un MAE de 225,88 dólares. La regresión lo reduce a 110,49, un 51 % menos.
- **Brecha entre entrenamiento y prueba:** el R² es 0,867 en entrenamiento y 0,692 en prueba. Con 20 variables y 284 filas, el modelo se ajusta de más a marcas con muy pocos ejemplos.
- **Predicciones negativas:** 6 de los 123 precios estimados son negativos. Una regresión lineal no sabe que un precio no puede bajar de cero.
- **Qué pesa más:** el precio se relaciona sobre todo con el almacenamiento, correlación de 0,71, y con la RAM, 0,64. La batería tiene correlación negativa, −0,40, porque los equipos de gama baja suelen traer baterías grandes.

## 9. Cómo mejorarlo

| Mejora | Qué resuelve |
|---|---|
| Predecir el logaritmo del precio | Evita precios negativos y reduce el peso de los equipos más caros |
| Agrupar las marcas con menos de 5 celulares en «Otras» | Quita coeficientes apoyados en uno o dos ejemplos |
| Ajustar el codificador solo con el entrenamiento y usar `handle_unknown="ignore"` | Evita que la prueba influya en la preparación y admite marcas nuevas |
| Regularización con Ridge o Lasso | Reduce la brecha entre entrenamiento y prueba |
| Validación cruzada de verdad, con `cross_val_score` | Da una estimación más estable que una sola partición de 123 filas |

## 10. Lecciones

1. **Mirar los datos antes de limpiarlos.** `desc_var` muestra los formatos del precio; sin ese paso, la expresión regular se escribe a ciegas.
2. **Borrar y extraer no son lo mismo.** Para el precio sirve borrar; para la pantalla hay que extraer.
3. **Corchetes simples o dobles cambian el tipo.** `df[col]` da una serie y `df[[col]]` una tabla.
4. **La semilla hace comparable el resultado.** Sin `random_state`, ninguna salida coincidiría con la esperada.
5. **Una métrica sola no basta.** El R² de 0,69 parece aceptable hasta que se ve que el error medio es de 110 dólares sobre una mediana de 299.
