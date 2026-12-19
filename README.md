# Análisis descriptivo y predicción de la modalidad de arma de fuego en suicidios registrados en Argentina (2017–2025)

Proyecto de ciencia de datos aplicada sobre los microdatos oficiales del **Sistema de Alerta Temprana de Suicidios (SAT-SS)** del Ministerio de Seguridad Nacional de la República Argentina (35.459 registros entre 2017 y 2025).

El análisis combina exploración estadística de registros administrativos incompletos con el entrenamiento, validación y evaluación de modelos de clasificación supervisada para estudiar qué factores se asocian con el uso de arma de fuego y hasta dónde permiten predecirlo.

* **Informe técnico completo:** [`docs/informe_tecnico_sat_ss.pdf`](docs/informe_tecnico_sat_ss.pdf)
* **Notebook reproducible:** [`notebooks/analisis_y_modelado_sat_ss.ipynb`](notebooks/analisis_y_modelado_sat_ss.ipynb)

---

## Contexto y objetivos

La Organización Mundial de la Salud incluye la restricción del acceso a los medios letales —entre ellos las armas de fuego— dentro de las intervenciones basadas en evidencia para la prevención del suicidio. Conocer en qué grupos y jurisdicciones concentra mayor peso esta modalidad aporta contexto útil para la lectura de registros públicos.

1. **Limpiar y documentar** el dataset administrativo siguiendo el manual oficial de carga, sin imputaciones arbitrarias.
2. **Describir la distribución** de los casos registrados por año, sexo, edad, franja horaria, tipo de lugar y provincia.
3. **Analizar el peso relativo del arma de fuego** según sexo, edad, provincia y evolución temporal.
4. **Evaluar la capacidad predictiva** comparando tres modelos de clasificación mediante validación cruzada estratificada y una única evaluación final en test.
5. **Interpretar los coeficientes** del modelo elegido y documentar con rigor sus alcances y limitaciones.

---

## Dataset y decisiones de preprocesamiento

Los datos provienen del archivo `datos_victimas.csv` publicado en el portal oficial [Datos Argentina](https://www.datos.gob.ar/dataset/suicidios-sistema-de-alerta-temprana-estadisticas-criminales-en-la-republica-argentina/resource/a137aae7-94d6-5248-9d98-ae766b67cff2) (**35.459 víctimas**, **35.443 hechos distintos**, **27 columnas originales**, sin filas duplicadas).

* **Selección de columnas:** se descartaron 16 columnas (identificadores, granularidad de departamento/localidad, columnas redundantes, columnas `*_otro` con valores mayormente nulos, `suicida_clase` con 24.194 `"Sin determinar"` y `suicida_identidad_genero` con 15.395 `"Sin determinar"`), conservando 11 columnas para el análisis.
* **Tratamiento de horarios:** según el manual SAT-SS, `11:11:11` (985 casos) indica sin dato y `00:00:00` (607 casos) puede corresponder a falta de dato. Se marcaron como faltantes (1.592 registros, 4,5 %) y la hora se agrupó en 4 franjas de 6 horas (`Madrugada`, `Mañana`, `Tarde`, `Noche`) más `Sin dato`.
* **Sin imputación artificial:** en el análisis descriptivo se conservaron todos los registros manteniendo `"Sin determinar"` como categoría propia.
* **Subconjunto de modelado:** se excluyeron 3.786 registros sin modalidad, sexo o edad determinados, quedando **31.673 casos (89,3 %)** con una variable objetivo binaria desbalanceada (**15,6 %** arma de fuego / **84,4 %** otra modalidad).
* **Prevención de fuga de datos (*data leakage*):** partición estratificada **80 % train (25.338) / 20 % test (6.335)** con `random_state=42` (diferencia máxima entre distribuciones de train y test: 1,05 puntos porcentuales). La codificación `OneHotEncoder(handle_unknown='ignore')` se encapsuló dentro de un `Pipeline` con `ColumnTransformer`.

---

## Principales hallazgos descriptivos

* **Evolución temporal:** los casos registrados pasaron de **3.262 en 2020** (mínimo) a **5.280 en 2025** (máximo, +61,9 %). En 2025 hubo 1.029 casos más que en 2024 y 708 de ellos corresponden a Buenos Aires, provincia que mejoró su forma de registrar según el Ministerio de Seguridad Nacional (2026). Por eso la subida se toma como un cambio en los casos registrados y no como una medida directa de cuánto ocurre.
* **Perfil general:** el **78,9 %** de los registros corresponde a varones (27.986) y el **20,6 %** a mujeres (7.291); los casos se concentran entre los 15 y 34 años (pico en 20–24 con 4.711 casos), en domicilio particular (**73,8 %**) y en Buenos Aires (**31,6 %**).
* **Modalidad según sexo y edad:** el ahorcamiento es la modalidad más frecuente en ambos sexos (74,0 % en varones y 72,7 % en mujeres). El arma de fuego representa el **17,7 % en varones** frente al **7,2 % en mujeres**, y en varones escala de manera sostenida con la edad desde el **9,3 % (15–19 años)** hasta el **48,4 % (80–84 años)**, mientras que en mujeres se mantiene siempre por debajo del promedio nacional (3,1 % a 13,2 %).
* **Brecha territorial y evolución:** el porcentaje de arma de fuego varía más de cuatro veces entre provincias, desde el **24,7 % en La Pampa** hasta el **5,9 % en Jujuy**. A lo largo del período, su participación relativa bajó del **19,6 % en 2017** al **13,6 % en 2025**.

![Evolución de casos registrados por año](assets/01_casos_por_anio.png)

![Porcentaje de arma de fuego según edad y sexo](assets/02_arma_edad_sexo.png)

![Porcentaje de arma de fuego por provincia](assets/03_arma_por_provincia.png)

---

## Modelado y resultados

Dado el desbalance de clases (un clasificador trivial que siempre predice *"No arma de fuego"* alcanza 84,4 % de *accuracy* sin detectar ningún caso positivo), se utilizó **`class_weight='balanced'`** y **`balanced_accuracy`** como métrica principal de selección con validación cruzada estratificada de 5 particiones (`StratifiedKFold`) y ajuste de hiperparámetros con `GridSearchCV`.

### Comparación de modelos en validación cruzada (5 folds)

| Modelo | Balanced Accuracy (base) | Desvío (CV) | Balanced Accuracy (ajustado) | Mejores hiperparámetros |
| :--- | :---: | :---: | :---: | :--- |
| **Regresión logística** *(elegido)* | **0,661** | 0,011 | **0,661** | `C = 1` |
| Árbol de decisión | 0,595 | 0,023 | 0,647 | `max_depth = 16`, `min_samples_leaf = 50` |
| Random Forest | 0,652 | 0,011 | 0,663 | `max_depth = 20`, `min_samples_leaf = 5` |

La diferencia entre Random Forest y Regresión Logística (**0,002**) es mucho menor que el desvío entre particiones (**0,011**), por lo que se las considera equivalentes y se elige la **Regresión Logística** por ser más simple e interpretable.

### Evaluación final del modelo elegido (Validación vs. Test)

| Métrica | Validación (CV) | Test (evaluación única) |
| :--- | :---: | :---: |
| Verdaderos positivos (VP) | 2.500 | 625 |
| Verdaderos negativos (VN) | 14.747 | 3.640 |
| Falsos positivos (FP) | 6.639 | 1.707 |
| Falsos negativos (FN) | 1.452 | 363 |
| **Accuracy** | 0,681 | 0,673 |
| **Balanced accuracy** | **0,661** | **0,657** |
| **Sensibilidad (Recall)** | **0,633** | **0,633** |
| **Especificidad** | 0,690 | 0,681 |
| **Precisión** | 0,274 | 0,268 |

Las métricas en test replican casi exactamente las de validación (sin signos de sobreajuste). El modelo detecta el **63,3 %** de los casos con arma de fuego (625 de 988), pero con una precisión de **0,268** (aproximadamente uno de cada cuatro casos señalados lo es realmente).

![Matriz de confusión en test](assets/04_matriz_confusion_test.png)

### Interpretación y prueba de ablación

Los coeficientes de la regresión logística confirman los patrones descriptivos: los tramos de **70 años o más** empujan con fuerza hacia el arma de fuego (+0,86 a +1,16), mientras que las edades jóvenes (15–34), Salta, Jujuy y lugares como geriátricos (-2,08) o vías del ferrocarril (-1,40) empujan en contra. Además, la categoría `Sin determinar` del lugar tiene un coeficiente positivo (+0,77) y un 19,0 % de arma de fuego, lo que sugiere que ese dato faltante no es azaroso, aunque en 2025 el registro del lugar cambió en Buenos Aires.

Sin el tipo de lugar, la `balanced accuracy` en validación baja de **0,661 a 0,654**, una caída menor que el desvío entre particiones de 0,011. Esto sugiere que el resto de las variables aporta información parecida.

![Categorías con más peso en la regresión logística](assets/05_coeficientes_modelo.png)

---

## Limitaciones y alcance

* **Conteos, no tasas de riesgo:** el dataset contiene únicamente casos registrados y no incluye denominadores poblacionales, por lo que los resultados describen proporciones entre casos y no riesgo poblacional.
* **Límite informativo de las variables:** los tres algoritmos convergen al mismo techo de rendimiento (~0,65–0,66), lo que indica que el límite está en las variables disponibles (el registro no incluye factores clave como la disponibilidad o tenencia de armas).
* **Naturaleza del registro:** al provenir de fuerzas de seguridad y no del sistema de salud, el registro no es exhaustivo y está sujeto a cambios administrativos como la actualización de carga en Buenos Aires en 2025.
* **Uso responsable:** el modelo describe asociaciones estadísticas entre perfiles del registro; no establece causalidad ni debe utilizarse para decisiones sobre personas individuales.

---

## Estructura del repositorio

```text
sat-ss-argentina-arma-de-fuego/
├── assets/
│   ├── 01_casos_por_anio.png
│   ├── 02_arma_edad_sexo.png
│   ├── 03_arma_por_provincia.png
│   ├── 04_matriz_confusion_test.png
│   └── 05_coeficientes_modelo.png
├── data/
│   └── datos_victimas.csv
├── docs/
│   └── informe_tecnico_sat_ss.pdf
├── notebooks/
│   └── analisis_y_modelado_sat_ss.ipynb
├── .gitignore
├── README.md
└── requirements.txt
```

---

## Cómo reproducir el proyecto

1. Clonar el repositorio:
   ```bash
   git clone https://github.com/NahuFlores/sat-ss-argentina-arma-de-fuego.git
   cd sat-ss-argentina-arma-de-fuego
   ```
2. Instalar dependencias (Python 3.10+):
   ```bash
   pip install -r requirements.txt
   ```
3. Abrir y ejecutar `notebooks/analisis_y_modelado_sat_ss.ipynb` en Jupyter o VS Code.

---

## Referencias

* Ministerio de Seguridad Nacional. (s. f.). *Hechos y víctimas de suicidios en la República Argentina. Total nacional* [Conjunto de datos]. Datos Argentina. [https://www.datos.gob.ar/dataset/suicidios-sistema-de-alerta-temprana-estadisticas-criminales-en-la-republica-argentina/resource/a137aae7-94d6-5248-9d98-ae766b67cff2](https://www.datos.gob.ar/dataset/suicidios-sistema-de-alerta-temprana-estadisticas-criminales-en-la-republica-argentina/resource/a137aae7-94d6-5248-9d98-ae766b67cff2)
* Ministerio de Seguridad Nacional. (2024). *Manual de usuario. Base SAT-SS 2024*. Datos Argentina. [https://www.datos.gob.ar/dataset/suicidios-sistema-de-alerta-temprana-estadisticas-criminales-en-la-republica-argentina/resource/6b729aea-12a1-53a9-a3e6-234024a676a2](https://www.datos.gob.ar/dataset/suicidios-sistema-de-alerta-temprana-estadisticas-criminales-en-la-republica-argentina/resource/6b729aea-12a1-53a9-a3e6-234024a676a2)
* Ministerio de Seguridad Nacional. (2026). *Sistema de Alerta Temprana. Sistema Nacional de Información Criminal: Suicidios. Años 2017-2025*. Dirección Nacional de Estadística Criminal. [https://www.datos.gob.ar/dataset/suicidios-sistema-de-alerta-temprana-estadisticas-criminales-en-la-republica-argentina/resource/7e59a8fa-b503-5cfa-a1da-7019b58796fc](https://www.datos.gob.ar/dataset/suicidios-sistema-de-alerta-temprana-estadisticas-criminales-en-la-republica-argentina/resource/7e59a8fa-b503-5cfa-a1da-7019b58796fc)
* Organización Mundial de la Salud. (2025, 25 de marzo). *Suicidio*. [https://www.who.int/es/news-room/fact-sheets/detail/suicide](https://www.who.int/es/news-room/fact-sheets/detail/suicide)

---

## Contexto

Este análisis fue desarrollado originalmente como proyecto final de la cátedra *Elementos de Aprendizaje de Máquina y Big Data* (Universidad Provincial del Sudoeste — UPSO) y posteriormente documentado y empaquetado como repositorio reproducible.

**Autor:** Nahuel Gustavo Flores