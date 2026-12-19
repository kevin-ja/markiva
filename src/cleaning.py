"""Limpieza del dataset."""

import argparse
from pathlib import Path

import pandas as pd

ID = "fullVisitorId"
REDUNDANTES = [
    "totals.hits",
    "trafficSource.medium",
    "device.isMobile",
    "device.operatingSystem",
]
CANALES = {
    "Referral": "referido",
    "Organic Search": "organico",
    "Direct": "directo",
    "Paid Search": "pagado",
    "Display": "pagado",
    "Affiliates": "pagado",
    "Social": "otros",
    "(Other)": "otros",
}
DISPOSITIVOS = {"desktop": "no_movil", "mobile": "movil", "tablet": "movil"}


def cargar_datos(ruta: str | Path) -> pd.DataFrame:
    """Lee el CSV con el ID como texto.

    Parameters
    ----------
    ruta : str | Path
        Ruta del CSV.

    Returns
    -------
    pd.DataFrame
        Dataset.
    """
    return pd.read_csv(ruta, dtype={ID: str})


def validar_rango(df: pd.DataFrame, columna: str, minimo: float, maximo: float) -> pd.DataFrame:
    """Elimina las filas fuera del rango.

    Parameters
    ----------
    df : pd.DataFrame
        Dataset.
    columna : str
        Columna a validar.
    minimo : float
        Valor mínimo.
    maximo : float
        Valor máximo.

    Returns
    -------
    pd.DataFrame
        Filas válidas.
    """
    return df[df[columna].between(minimo, maximo)]


def eliminar_redundantes(df: pd.DataFrame, columnas: list[str]) -> pd.DataFrame:
    """Quita columnas redundantes.

    Parameters
    ----------
    df : pd.DataFrame
        Dataset.
    columnas : list[str]
        Columnas a quitar.

    Returns
    -------
    pd.DataFrame
        Dataset sin esas columnas.
    """
    return df.drop(columns=columnas)


def agrupar_categorias(df: pd.DataFrame, columna: str, grupos: dict[str, str]) -> pd.DataFrame:
    """Agrupa las categorías de una columna.

    Parameters
    ----------
    df : pd.DataFrame
        Dataset.
    columna : str
        Columna a agrupar.
    grupos : dict[str, str]
        Grupo de cada categoría.

    Returns
    -------
    pd.DataFrame
        Dataset con la columna agrupada.
    """
    desconocidas = set(df[columna].unique()) - set(grupos)
    if desconocidas:
        raise ValueError(f"Categorías sin grupo en {columna}: {desconocidas}")
    return df.assign(**{columna: df[columna].map(grupos)})


def clean(df: pd.DataFrame) -> pd.DataFrame:
    """Aplica toda la limpieza.

    Parameters
    ----------
    df : pd.DataFrame
        Dataset.

    Returns
    -------
    pd.DataFrame
        Dataset limpio.
    """
    return (
        df.pipe(eliminar_redundantes, REDUNDANTES)
        .pipe(validar_rango, "bounce_prop", 0, 1)
        .pipe(agrupar_categorias, "channelGrouping", CANALES)
        .pipe(agrupar_categorias, "device.deviceCategory", DISPOSITIVOS)
        .reset_index(drop=True)
    )


def main() -> None:
    """Limpia el dataset y lo guarda."""
    parser = argparse.ArgumentParser(description="Limpia el dataset y guarda el resultado.")
    parser.add_argument("entrada", help="CSV original, por ejemplo data/1_raw/data.csv")
    parser.add_argument("salida", help="CSV limpio, por ejemplo data/2_cleaned/data.csv")
    args = parser.parse_args()

    original = cargar_datos(args.entrada)
    limpio = clean(original)

    salida = Path(args.salida)
    salida.parent.mkdir(parents=True, exist_ok=True)
    limpio.to_csv(salida, index=False)
    print(f"Filas: {len(original)} -> {len(limpio)}")
    print(f"Columnas: {original.shape[1]} -> {limpio.shape[1]}")
    print(f"Guardado en {salida}")


if __name__ == "__main__":
    main()
