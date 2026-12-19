"""Tabla de features A: engagement."""

import argparse
from pathlib import Path

import pandas as pd

from cleaning import ID, cargar_datos
from pipelines.pipeline_a import crear_features_a


def construir_features_a(df: pd.DataFrame) -> pd.DataFrame:
    """Construye la tabla de features A.

    Parameters
    ----------
    df : pd.DataFrame
        Dataset limpio.

    Returns
    -------
    pd.DataFrame
        ID, frecuencia, profundidad y rebote.
    """
    features = crear_features_a().fit_transform(df)
    return pd.concat([df[[ID]].reset_index(drop=True), features.reset_index(drop=True)], axis=1)


def guardar(features: pd.DataFrame, ruta: str | Path) -> None:
    """Guarda la tabla en un CSV.

    Parameters
    ----------
    features : pd.DataFrame
        Tabla de features.
    ruta : str | Path
        Ruta del CSV.
    """
    ruta = Path(ruta)
    ruta.parent.mkdir(parents=True, exist_ok=True)
    features.to_csv(ruta, index=False)
    print(f"{len(features)} filas y {features.shape[1]} columnas guardadas en {ruta}")


def main() -> None:
    """Genera la tabla de features A."""
    parser = argparse.ArgumentParser(description="Genera la tabla de features A.")
    parser.add_argument("entrada", help="CSV limpio, por ejemplo data/2_cleaned/data.csv")
    parser.add_argument("salida", help="por ejemplo data/3_processed/feature_table_a.csv")
    args = parser.parse_args()
    guardar(construir_features_a(cargar_datos(args.entrada)), args.salida)


if __name__ == "__main__":
    main()
