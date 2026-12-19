"""Tabla de features B: engagement y adquisición."""

import argparse

import pandas as pd

from cleaning import cargar_datos
from feature_engineering_a import construir_features_a, guardar

ES_MOVIL = {"movil": "si", "no_movil": "no"}


def construir_features_b(df: pd.DataFrame) -> pd.DataFrame:
    """Construye la tabla de features B.

    Parameters
    ----------
    df : pd.DataFrame
        Dataset limpio.

    Returns
    -------
    pd.DataFrame
        Features A más canal y es_movil.
    """
    return construir_features_a(df).assign(
        canal=df["channelGrouping"],
        es_movil=df["device.deviceCategory"].map(ES_MOVIL),
    )


def main() -> None:
    """Genera la tabla de features B."""
    parser = argparse.ArgumentParser(description="Genera la tabla de features B.")
    parser.add_argument("entrada", help="CSV limpio, por ejemplo data/2_cleaned/data.csv")
    parser.add_argument("salida", help="por ejemplo data/3_processed/feature_table_b.csv")
    args = parser.parse_args()
    guardar(construir_features_b(cargar_datos(args.entrada)), args.salida)


if __name__ == "__main__":
    main()
