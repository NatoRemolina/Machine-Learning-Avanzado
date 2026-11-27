# Tarea 1 — Balance: plantilla frente a versión resuelta

Comparación celda por celda entre la [plantilla original](plantilla/M6U1_Tarea_1.ipynb) y el [notebook resuelto](resuelto/M6U1_Tarea_1_Resuelto.ipynb).

## 1. En una línea

**Solo cambiaron las 7 funciones calificadas: 22 líneas nuevas.** Las otras 92 celdas son idénticas a la plantilla. Al volver a ejecutar el código, **las 7 funciones reproducen todas las salidas esperadas** del enunciado.

| | Plantilla | Resuelto |
|---|---:|---:|
| Celdas | 99 | 99 |
| Celdas de código | 34 | 34 |
| Celdas modificadas | — | **7** |
| Celdas añadidas o eliminadas | — | 0 |
| Celdas de código con salida guardada | 0 | 0 |

> **Sobre la calificación.** El notebook resuelto se guardó sin salidas, porque Colab tenía activa la opción de omitir las salidas al guardar. Por eso no trae el registro de las pruebas ni del envío a UNCode. Los resultados de este balance provienen de una nueva ejecución del mismo código, hecha el 26 de noviembre de 2026.

## 2. Lo que se escribió en cada función

| Punto | Función | Plantilla | Líneas | Qué se escribió |
|---|---|---|---:|---|
| 2.1 | `endog_exog` | `endog, exog = ..., ...` | 1 | La columna `Price ($)` como serie y el resto del `DataFrame` con `drop` |
| 2.2 | `desc_var` | `counts = ...` | 1 | `df[col].value_counts()` |
| 3.1 | `prep_endog` | `endog_p = ...` | 1 | Reemplazo con expresión regular de todo lo que no sea dígito o punto, y conversión a `float` |
| 3.2 | `prep_exog` | `exog_p = ...` | 11 | *One-hot* de la marca, extracción del primer número de las otras cuatro columnas y unión horizontal de ambos bloques |
| 4.1 | `cross_val` | Cuatro variables en `...` | 3 | Una llamada a `train_test_split` con `test_size=p` y la semilla recibida |
| 4.2 | `regression` | `model = ...` | 1 | `LinearRegression().fit(...)` |
| 5.1 | `evaluate` | Tres variables en `...` | 4 | Predicción sobre la prueba y las tres métricas |
| | | **Total** | **22** | |

Seis de las siete funciones se resuelven en una a cuatro líneas. El trabajo real está en `prep_exog`, que concentra la mitad del código.

## 3. Lo que se dejó tal cual y por qué

| Celda de la plantilla | Por qué no se tocó |
|---|---|
| Instalación del calificador e inicio de sesión | Son el mecanismo de calificación |
| `pip install -U scikit-learn` | Venía en la plantilla; instala la última versión en lugar de la 1.2.2 de referencia |
| Carga de `cellphone.parquet` | Fija los datos sobre los que se comparan las salidas |
| Celdas de prueba con `p = 0.3` y `random_state = 0` | Las pruebas comparan medias, coeficientes y métricas exactas |
| Encabezados «FUNCIÓN CALIFICADA endog_exog» repetidos | El calificador busca el nombre de la definición, no el del comentario |
| `run_test` y `submit_task` | Registran las pruebas y la entrega |

## 4. Salida esperada frente a salida obtenida

Valores de la nueva ejecución, con Python 3.14, pandas 3.1.1, NumPy 2.5.5 y scikit-learn 1.9.1.

| Punto | Salida esperada | Salida obtenida | Lectura |
|---|---|---|---|
| Datos | 6 columnas | Igual | ✅ |
| 2.1 | `(407,)` y `(407, 5)` | Igual; `endog` es `Series` y `exog` es `DataFrame` | ✅ |
| 2.2 | 89 precios distintos; los más frecuentes, `$149` con 18 y `$199`, `$279` con 15 | Mismos conteos; la serie se llama `count` | ✅ Solo cambia el pie de la salida desde pandas 2 |
| 2.2 | 16 marcas, de Samsung con 79 a Sony y CAT con 1 | Igual | ✅ |
| 3.1 | 999.0, 1199.0, 899.0, 279.0, 799.0 … 649.0, tipo `float64` | Igual | ✅ |
| 3.2 | Forma `(407, 20)` | Igual | ✅ |
| 3.2 | Media 240.64162162162165 | Igual, con todos los decimales | ✅ |
| 4.1 | Formas 284 y 123; medias 413.1232394366197 y 397.2113821138211 | Igual | ✅ |
| 4.2 | Media de coeficientes 21.956117370855814 | 21.95611737087561 | ✅ Difiere desde el undécimo decimal |
| 4.2 | Intercepto −2009.9467842481895 | −2009.9467842477188 | ✅ Difiere desde el noveno decimal |
| 5.1 | R² 0.692024176584816 | 0.6920241765848717 | ✅ |
| 5.1 | MSE 25160.88989779909 | 25160.889897794535 | ✅ |
| 5.1 | MAE 110.49360513638557 | 110.49360513638109 | ✅ |

Las diferencias en los últimos decimales vienen de las rutinas numéricas de cada versión de NumPy y no cambian ningún resultado.

## 5. Lo que no estaba explícito y hubo que decidir

| Decisión | Qué decía el enunciado | Qué se hizo | Por qué |
|---|---|---|---|
| **Qué caracteres conservar en el precio** | «Extraer únicamente los valores numéricos» | Conservar dígitos y punto con `[^0-9.]` | Hay precios como `$1,299 `, con símbolo, coma de miles y espacio final. La expresión los elimina a todos y dejaría pasar un decimal si lo hubiera |
| **Cómo limpiar las exógenas** | «Algo equivalente a la limpieza de la endógena» | **Extraer el primer número** en lugar de borrar lo que no es número | La pantalla trae valores como `6.8 + 3.9` y `7.6 (unfolded)`. Borrar caracteres daría `6.83.9`, que no es un número; tomar el primero da 6.8 y 7.6 |
| **Columnas con espacio en el nombre** | No lo advierte | Quitar `Brand` y procesar las restantes, sin nombrarlas | Evita escribir `'Storage '` y `'RAM '` con su espacio final |
| **Batería** | La pista dice no modificarla | Pasa por la misma extracción | Ya es entera; convertirla a texto y extraer el número la deja igual |
| **Salida del codificador** | Usar `OneHotEncoder` | Añadir `.toarray()` | Por defecto devuelve una matriz dispersa, que no se puede unir con `np.hstack` |
| **Orden de las columnas** | No lo fija | 16 columnas de marca y luego las 4 numéricas | La media de la matriz y las métricas no dependen del orden |
| **Partición** | «Validación cruzada» | Una sola división con `train_test_split` | Es lo que describen los parámetros y las salidas esperadas |

## 6. Cómo quedó el notebook resuelto

- **Sin salidas ni contadores de ejecución:** los metadatos de Colab traen `private_outputs` activo, así que las salidas no se guardaron en el archivo.
- **Código verificado aparte:** las 7 funciones se ejecutaron sobre el mismo `cellphone.parquet` y coinciden con el enunciado, como muestra la sección 4.
- **Pendiente:** registrar la nota de UNCode y, si se quiere dejar evidencia, guardar una copia del notebook con las salidas visibles.

## 7. Balance final

| Aspecto | Estado |
|---|---|
| Funciones completadas | 7 de 7 |
| Salidas esperadas reproducidas | Todas |
| Pruebas y envío oficial en UNCode | Sin registro en el archivo; nota por confirmar |
| Fidelidad a la plantilla | Solo se modificaron las celdas calificadas |
| Plantilla original | ✅ [archivada](plantilla/M6U1_Tarea_1.ipynb), con su [enunciado explicado](plantilla/enunciado.md) |
| Documentación de la solución | ✅ [paso a paso](resuelto/paso_a_paso.md), [notebook explicado](resuelto/M6U1_Tarea_1_Explicado.ipynb) y [guía de estudio](resuelto/Tarea1_Guia_de_estudio.pdf) |
