"""Pipeline del modelo A: features y KMeans."""

import argparse
import json
from datetime import UTC, datetime
from importlib.metadata import version
from pathlib import Path

import joblib
import numpy as np
from sklearn.cluster import KMeans
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

from pipelines.transformers import RecortePercentil, Renombrar

COLUMNAS = {
    "sessionId": "frecuencia",
    "totals.pageviews": "profundidad",
    "bounce_prop": "rebote",
}
CON_EXTREMOS = ["sessionId", "totals.pageviews"]
K = 3
SEMILLA = 0


def crear_features_a() -> Pipeline:
    """Crea los pasos de recorte, logaritmo y escala.

    Returns
    -------
    Pipeline
        Pipeline de features.
    """
    extremos = Pipeline(
        [
            ("recorte", RecortePercentil(0.99)),
            ("logaritmo", FunctionTransformer(np.log1p, feature_names_out="one-to-one")),
        ]
    )
    columnas = ColumnTransformer(
        [
            ("extremos", extremos, CON_EXTREMOS),
            ("rebote", "passthrough", ["bounce_prop"]),
        ],
        verbose_feature_names_out=False,
    )
    return Pipeline(
        [
            ("columnas", columnas),
            ("escala", StandardScaler()),
            ("nombres", Renombrar(COLUMNAS)),
        ]
    ).set_output(transform="pandas")


def crear_pipeline_a(k: int = K) -> Pipeline:
    """Crea el pipeline de features y KMeans.

    Parameters
    ----------
    k : int, optional
        Número de grupos.

    Returns
    -------
    Pipeline
        Pipeline sin entrenar.
    """
    return Pipeline(
        [
            ("features", crear_features_a()),
            ("modelo", KMeans(n_clusters=k, n_init=10, random_state=SEMILLA)),
        ]
    )


def metadatos(pipeline: Pipeline, n_filas: int) -> dict:
    """Resume el pipeline entrenado.

    Parameters
    ----------
    pipeline : Pipeline
        Pipeline entrenado.
    n_filas : int
        Filas de entrenamiento.

    Returns
    -------
    dict
        Parámetros y versiones.
    """
    features = pipeline.named_steps["features"]
    recorte = features.named_steps["columnas"].named_transformers_["extremos"]["recorte"]
    escala = features.named_steps["escala"]
    nombres = list(COLUMNAS.values())
    return {
        "entrenado": datetime.now(UTC).isoformat(timespec="seconds"),
        "filas_entrenamiento": n_filas,
        "k": int(pipeline.named_steps["modelo"].n_clusters),
        "semilla": SEMILLA,
        "limites_recorte": dict(zip(CON_EXTREMOS, recorte.limites_.tolist(), strict=True)),
        "medias": dict(zip(nombres, escala.mean_.tolist(), strict=True)),
        "desviaciones": dict(zip(nombres, escala.scale_.tolist(), strict=True)),
        "versiones": {p: version(p) for p in ["scikit-learn", "pandas", "numpy", "joblib"]},
    }


def main() -> None:
    """Entrena el pipeline y lo guarda."""
    from cleaning import cargar_datos, clean

    parser = argparse.ArgumentParser(description="Entrena y guarda el pipeline del modelo A.")
    parser.add_argument("--entrada", default="data/1_raw/data.csv")
    parser.add_argument("--salida", default="artifacts")
    args = parser.parse_args()

    limpio = clean(cargar_datos(args.entrada))
    pipeline = crear_pipeline_a().fit(limpio)

    salida = Path(args.salida)
    salida.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, salida / "pipeline_a.joblib")
    (salida / "pipeline_a.json").write_text(
        json.dumps(metadatos(pipeline, len(limpio)), indent=2, ensure_ascii=False) + "\n"
    )
    print(f"Pipeline A entrenado con {len(limpio)} filas y guardado en {salida}")


if __name__ == "__main__":
    main()
