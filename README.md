## 1. Problema de negocio

Una tienda online no distingue bien qué tipos de clientes visitan su web, y eso le dificulta personalizar el marketing y retenerlos.

El reto es agrupar a esos visitantes (unos 10.000, con datos de Google Analytics) según cómo se comportan: por dónde llegan, qué dispositivo usan, cuánto navegan y si se van enseguida. Con esos grupos, la empresa puede dirigir a cada uno la campaña que mejor encaje con su comportamiento, en lugar de enviar la misma a todos.

## 2. Traducción del problema de negocio a un problema técnico

La solución es construir un **modelo de clustering**: un algoritmo que agrupa automáticamente a los visitantes que se comportan de forma parecida. Es aprendizaje no supervisado, porque el dataset no trae grupos definidos de antemano.

- **Entrada:** una fila por visitante, con variables que resumen su comportamiento.
- **Salida:** el grupo al que pertenece cada visitante.
- **Resultado esperado:** pocos grupos, estables, fáciles de explicar y útiles para asignar una campaña distinta a cada uno.

## 3. Modelado de datos

Se comparan dos formas de representar a cada visitante.

### Tabla de features A: engagement

**Qué representa:** cuánto se involucra el visitante con el sitio, es decir, cuántas veces vuelve, cuánto navega y si se va enseguida.

**Por qué es relevante:** permite distinguir niveles de interés. No conviene la misma campaña para quien explora mucho en una sola visita que para quien vuelve seguido pero se va rápido.

### Tabla de features B: engagement + adquisición

**Qué representa:** lo mismo que la tabla de features A, más el canal por el que llega el visitante y si usa un dispositivo móvil.

**Por qué es relevante:** el canal y el dispositivo indican dónde y cómo alcanzar a cada grupo. Sirve para comprobar si incluirlos revela grupos útiles que la tabla de features A no detecta.

## 4. Estructura del proyecto

```
├── README.md
├── requirements.txt               librerías necesarias
├── src/                           código
│   ├── eda.py                     explora los datos y revisa su calidad
│   ├── cleaning.py                limpia los datos
│   ├── feature_engineering_a.py   crea la tabla A: comportamiento
│   ├── feature_engineering_b.py   crea la tabla B: comportamiento, canal y dispositivo
│   ├── modeling.py                entrena los dos modelos y elige el número de grupos
│   └── pipelines/                 modelo final, listo para usar con visitantes nuevos
│       ├── pipeline_a.py          une las transformaciones con el modelo A y lo guarda
│       └── transformers.py        transformaciones propias que usa el pipeline
├── mlflow_tracking/               registro de los experimentos en MLflow
│   ├── config.py                  servidor, experimento y nombre del modelo
│   ├── resultados.py              lee y valida los resultados del modelado
│   ├── registro.py                escribe los runs y el modelo en MLflow
│   └── registrar.py               comando que registra todo
├── data/                          datos
│   ├── 1_raw/                     dataset original, incluido en el repositorio
│   ├── 2_cleaned/                 datos limpios (lo genera cleaning.py)
│   ├── 3_processed/               tablas A y B (las generan feature_engineering_a.py y _b.py)
│   └── 4_clusters/                métricas y grupo de cada visitante (lo genera modeling.py)
└── artifacts/                     modelo final (lo genera pipeline_a.py)
```

Cada script crea su carpeta de salida si no existe.

## 5. Cómo ejecutarlo

Requiere Python 3.12. Desde la raíz del proyecto:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

El repositorio solo trae el dataset original, en `data/1_raw/`. Las demás carpetas se generan al ejecutar los scripts en este orden:

```bash
# 1. Análisis exploratorio (solo muestra los cuadros)
python src/eda.py data/1_raw/data.csv

# 2. Limpieza
python src/cleaning.py data/1_raw/data.csv data/2_cleaned/data.csv

# 3. Tablas de features A y B
python src/feature_engineering_a.py data/2_cleaned/data.csv data/3_processed/feature_table_a.csv
python src/feature_engineering_b.py data/2_cleaned/data.csv data/3_processed/feature_table_b.csv

# 4. Modelos A y B, y elección del número de grupos (tarda varios minutos)
python src/modeling.py

# 5. Modelo elegido (A), entrenado y guardado en artifacts/
PYTHONPATH=src python -m pipelines.pipeline_a
```

## 6. Registro de experimentos en MLflow

Con los pasos anteriores ya ejecutados, este comando, desde la raíz del proyecto, registra sus resultados sin volver a entrenar:

```bash
PYTHONPATH=src python -m mlflow_tracking.registrar
```

Registra en el experimento `segmentacion-visitantes`:

- **`modelo-a` y `modelo-b`:** parámetros, criterios y perfil de los grupos, con un run hijo por cada k probado.
- **`pipeline-a`:** el modelo final, que además se guarda como una versión de `segmentador-visitantes` en el registro de modelos.

Si los resultados no cambiaron, no se registran de nuevo. Con `--forzar` se registran igual.

Por defecto se guarda en local, en `mlflow.db` y `mlruns/`. Para verlo:

```bash
mlflow ui --backend-store-uri sqlite:///mlflow.db
```

Para usar un servidor propio basta con definir estas variables antes de ejecutar el comando, sin cambiar el código:

| Variable | Uso |
|---|---|
| `MLFLOW_TRACKING_URI` | Dirección del servidor |
| `MLFLOW_TRACKING_USERNAME` y `MLFLOW_TRACKING_PASSWORD`, o `MLFLOW_TRACKING_TOKEN` | Credenciales, si el servidor las pide |
| `MLFLOW_EXPERIMENT_NAME` | Otro nombre de experimento (opcional) |
| `MLFLOW_MODELO_REGISTRADO` | Otro nombre de modelo (opcional) |
