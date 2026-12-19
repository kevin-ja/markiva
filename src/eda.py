"""Análisis exploratorio del dataset."""

import argparse

import numpy as np
import pandas as pd

ID = "fullVisitorId"
PROPORCIONES = ["bounce_prop", "weekend_prop", "device.isMobile"]
PSEUDO_NULOS = ["(none)", "(not set)"]
SO_MOVILES = ["iOS", "Android", "Windows Phone"]
TRAMOS_SESIONES = {
    "bins": [0, 1, 2, 4, 7, np.inf],
    "labels": ["1", "2", "3-4", "5-7", "8 o más"],
}


def cargar_datos(ruta: str) -> pd.DataFrame:
    """Lee el CSV con el ID como texto.

    Parameters
    ----------
    ruta : str
        Ruta del CSV.

    Returns
    -------
    pd.DataFrame
        Dataset.
    """
    return pd.read_csv(ruta, dtype={ID: str})


def columnas_numericas(df: pd.DataFrame) -> list[str]:
    """Lista las columnas numéricas.

    Parameters
    ----------
    df : pd.DataFrame
        Dataset.

    Returns
    -------
    list[str]
        Nombres.
    """
    return df.select_dtypes("number").columns.tolist()


def columnas_categoricas(df: pd.DataFrame) -> list[str]:
    """Lista las columnas categóricas.

    Parameters
    ----------
    df : pd.DataFrame
        Dataset.

    Returns
    -------
    list[str]
        Nombres.
    """
    return [c for c in df.columns if c != ID and c not in columnas_numericas(df)]


def dimensiones(df: pd.DataFrame) -> pd.DataFrame:
    """Cuenta filas, columnas y visitantes.

    Parameters
    ----------
    df : pd.DataFrame
        Dataset.

    Returns
    -------
    pd.DataFrame
        Conteos.
    """
    return pd.DataFrame(
        {"valor": [len(df), df.shape[1], df[ID].nunique()]},
        index=["filas", "columnas", "visitantes distintos"],
    )


def nulos(df: pd.DataFrame) -> pd.DataFrame:
    """Cuenta los nulos por columna.

    Parameters
    ----------
    df : pd.DataFrame
        Dataset.

    Returns
    -------
    pd.DataFrame
        Cantidad y porcentaje.
    """
    return pd.DataFrame({"nulos": df.isna().sum(), "%": df.isna().mean() * 100})


def pseudo_nulos(df: pd.DataFrame) -> pd.DataFrame:
    """Cuenta categorías que parecen nulos.

    Parameters
    ----------
    df : pd.DataFrame
        Dataset.

    Returns
    -------
    pd.DataFrame
        Cantidad y porcentaje.
    """
    filas = [
        {"columna": c, "valor": v, "filas": (df[c] == v).sum(), "%": (df[c] == v).mean() * 100}
        for c in columnas_categoricas(df)
        for v in PSEUDO_NULOS
        if (df[c] == v).any()
    ]
    return pd.DataFrame(filas, columns=["columna", "valor", "filas", "%"]).set_index("columna")


def tipos_de_datos(df: pd.DataFrame) -> pd.DataFrame:
    """Clasifica las columnas por tipo.

    Parameters
    ----------
    df : pd.DataFrame
        Dataset.

    Returns
    -------
    pd.DataFrame
        Columnas por tipo.
    """

    def tipo(columna: str) -> str:
        """Clasifica una columna.

        Parameters
        ----------
        columna : str
            Nombre de la columna.

        Returns
        -------
        str
            Tipo.
        """
        if columna == ID:
            return "identificador"
        if columna in columnas_categoricas(df):
            return "categórica"
        return "numérica discreta" if (df[columna].dropna() % 1 == 0).all() else "numérica continua"

    tipos = pd.Series({c: tipo(c) for c in df.columns})
    return pd.DataFrame(
        [
            {"tipo": t, "cantidad": len(g), "columnas": ", ".join(g.index)}
            for t, g in tipos.groupby(tipos, sort=False)
        ]
    ).set_index("tipo")


def duplicados(df: pd.DataFrame) -> pd.DataFrame:
    """Cuenta filas, IDs y perfiles repetidos.

    Parameters
    ----------
    df : pd.DataFrame
        Dataset.

    Returns
    -------
    pd.DataFrame
        Conteos.
    """
    sin_id = df.drop(columns=ID)
    repetidas = sin_id.duplicated(keep=False)
    return pd.DataFrame(
        {
            "cantidad": [
                df.duplicated().sum(),
                df[ID].duplicated().sum(),
                repetidas.sum(),
                len(sin_id[repetidas].drop_duplicates()),
            ]
        },
        index=[
            "filas idénticas",
            "IDs repetidos",
            "visitantes con perfil repetido (sin contar el ID)",
            "perfiles repetidos",
        ],
    )


def perfiles_repetidos(df: pd.DataFrame, top: int = 1) -> pd.DataFrame:
    """Lista los perfiles más repetidos.

    Parameters
    ----------
    df : pd.DataFrame
        Dataset.
    top : int, optional
        Número de perfiles.

    Returns
    -------
    pd.DataFrame
        Perfiles con sus IDs.
    """
    columnas = [c for c in df.columns if c != ID]
    ids = df.groupby(columnas, dropna=False)[ID].agg(list)
    ids = ids[ids.str.len() > 1]
    ids = ids.loc[ids.str.len().sort_values(ascending=False, kind="stable").index]
    filas = [
        {"perfil": n, "veces": len(grupo), ID: i}
        for n, grupo in enumerate(ids.head(top), start=1)
        for i in grupo
    ]
    return pd.DataFrame(filas, columns=["perfil", "veces", ID]).set_index("perfil")


def atipicos(df: pd.DataFrame) -> pd.DataFrame:
    """Detecta atípicos con IQR y percentil 99.

    Parameters
    ----------
    df : pd.DataFrame
        Dataset.

    Returns
    -------
    pd.DataFrame
        Resumen por columna.
    """
    filas = {}
    for c in columnas_numericas(df):
        x = df[c]
        q1, q3 = x.quantile([0.25, 0.75])
        inferior, superior = q1 - 1.5 * (q3 - q1), q3 + 1.5 * (q3 - q1)
        fuera = (x < inferior) | (x > superior)
        p99 = x.quantile(0.99)
        extremos = x > p99
        desvios = (x - x.mean()) ** 2
        filas[c] = {
            "límite superior": superior,
            "atípicos": fuera.sum(),
            "%": fuera.mean() * 100,
            "máximo": x.max(),
            "percentil 99": p99,
            "filas sobre p99": extremos.sum(),
            "% varianza sobre p99": desvios[extremos].sum() / desvios.sum() * 100,
        }
    cuadro = pd.DataFrame.from_dict(filas, orient="index")
    return cuadro.astype({"atípicos": int, "filas sobre p99": int})


def correlacion_numericas(df: pd.DataFrame, metodo: str = "spearman") -> pd.DataFrame:
    """Correlaciona las columnas numéricas.

    Parameters
    ----------
    df : pd.DataFrame
        Dataset.
    metodo : str, optional
        Método de correlación.

    Returns
    -------
    pd.DataFrame
        Matriz de correlación.
    """
    return df[columnas_numericas(df)].corr(method=metodo)


def v_de_cramer(a: pd.Series, b: pd.Series) -> float:
    """Calcula la V de Cramér.

    Parameters
    ----------
    a : pd.Series
        Primera variable.
    b : pd.Series
        Segunda variable.

    Returns
    -------
    float
        Valor entre 0 y 1.
    """
    tabla = pd.crosstab(a, b).to_numpy()
    n = tabla.sum()
    esperado = np.outer(tabla.sum(axis=1), tabla.sum(axis=0)) / n
    chi2 = ((tabla - esperado) ** 2 / esperado).sum()
    grados = min(tabla.shape) - 1
    return float(np.sqrt(chi2 / (n * grados))) if grados else np.nan


def correlacion_categoricas(df: pd.DataFrame) -> pd.DataFrame:
    """Relaciona las columnas categóricas.

    Parameters
    ----------
    df : pd.DataFrame
        Dataset.

    Returns
    -------
    pd.DataFrame
        Matriz de V de Cramér.
    """
    datos = df[columnas_categoricas(df) + ["device.isMobile"]].copy()
    datos["sessionId"] = pd.cut(df["sessionId"], **TRAMOS_SESIONES).astype(str)
    return pd.DataFrame(
        [[v_de_cramer(datos[a], datos[b]) for b in datos] for a in datos],
        index=datos.columns,
        columns=datos.columns,
    )


def pares_altos(matriz: pd.DataFrame, umbral: float = 0.70) -> pd.DataFrame:
    """Lista los pares con relación alta.

    Parameters
    ----------
    matriz : pd.DataFrame
        Matriz de relación.
    umbral : float, optional
        Relación mínima.

    Returns
    -------
    pd.DataFrame
        Pares ordenados.
    """
    columnas = matriz.columns
    filas = [
        {"columna 1": a, "columna 2": b, "relación": matriz.loc[a, b]}
        for i, a in enumerate(columnas)
        for b in columnas[i + 1 :]
        if abs(matriz.loc[a, b]) >= umbral
    ]
    cuadro = pd.DataFrame(filas, columns=["columna 1", "columna 2", "relación"])
    return cuadro.sort_values("relación", key=abs, ascending=False).set_index("columna 1")


def asimetria(df: pd.DataFrame) -> pd.DataFrame:
    """Mide la asimetría antes y después de transformar.

    Parameters
    ----------
    df : pd.DataFrame
        Dataset.

    Returns
    -------
    pd.DataFrame
        Skewness por columna.
    """
    x = df[columnas_numericas(df)]
    recortado = x.clip(upper=x.quantile(0.99), axis=1)
    cuadro = pd.DataFrame(
        {
            "skewness": x.skew(),
            "con ln(1+x)": np.log1p(x).skew(),
            "con recorte p99 y ln(1+x)": np.log1p(recortado).skew(),
        }
    )
    return cuadro.sort_values("skewness", ascending=False)


def varianza(df: pd.DataFrame) -> pd.DataFrame:
    """Calcula la varianza de las numéricas.

    Parameters
    ----------
    df : pd.DataFrame
        Dataset.

    Returns
    -------
    pd.DataFrame
        Varianza por columna.
    """
    return df[columnas_numericas(df)].var().sort_values(ascending=False).to_frame("varianza")


def valor_dominante(df: pd.DataFrame, umbral: float = 70) -> pd.DataFrame:
    """Busca columnas con un valor dominante.

    Parameters
    ----------
    df : pd.DataFrame
        Dataset.
    umbral : float, optional
        Porcentaje mínimo.

    Returns
    -------
    pd.DataFrame
        Valor y porcentaje.
    """
    filas = {}
    for c in df.columns.drop(ID):
        frecuencia = df[c].value_counts(normalize=True) * 100
        filas[c] = {"valor dominante": frecuencia.index[0], "% de filas": frecuencia.iloc[0]}
    cuadro = pd.DataFrame.from_dict(filas, orient="index")
    cuadro = cuadro[cuadro["% de filas"] >= umbral]
    return cuadro.sort_values("% de filas", ascending=False)


def cardinalidad(df: pd.DataFrame, minimo: float = 1) -> pd.DataFrame:
    """Cuenta categorías y categorías raras.

    Parameters
    ----------
    df : pd.DataFrame
        Dataset.
    minimo : float, optional
        Porcentaje para no ser rara.

    Returns
    -------
    pd.DataFrame
        Resumen por columna.
    """
    filas = {}
    for c in columnas_categoricas(df):
        frecuencia = df[c].value_counts(normalize=True) * 100
        raras = frecuencia[frecuencia < minimo].index
        filas[c] = {
            "valores únicos": len(frecuencia),
            "categorías raras": len(raras),
            "cuáles": ", ".join(raras) or "ninguna",
        }
    return pd.DataFrame.from_dict(filas, orient="index").sort_values(
        "valores únicos", ascending=False, kind="stable"
    )


def valores_invalidos(df: pd.DataFrame) -> pd.DataFrame:
    """Cuenta valores fuera de rango.

    Parameters
    ----------
    df : pd.DataFrame
        Dataset.

    Returns
    -------
    pd.DataFrame
        Filas por regla.
    """
    reglas = {f"{c} fuera de 0 a 1": ~df[c].between(0, 1) for c in PROPORCIONES}
    reglas["hour fuera de 0 a 23"] = ~df["hour"].between(0, 23)
    reglas["sessionId no es un entero desde 1"] = (df["sessionId"] < 1) | (df["sessionId"] % 1 != 0)
    reglas["totals.pageviews menor que 1"] = df["totals.pageviews"] < 1
    reglas["totals.hits menor que totals.pageviews"] = df["totals.hits"] < df["totals.pageviews"]
    return pd.DataFrame({"filas": {regla: int(m.sum()) for regla, m in reglas.items()}})


def inconsistencias(df: pd.DataFrame) -> pd.DataFrame:
    """Cuenta contradicciones entre columnas.

    Parameters
    ----------
    df : pd.DataFrame
        Dataset.

    Returns
    -------
    pd.DataFrame
        Filas por regla.
    """

    def no_entero(columna: str) -> pd.Series:
        """Marca conteos que no dan un entero.

        Parameters
        ----------
        columna : str
            Columna de proporción.

        Returns
        -------
        pd.Series
            Filas marcadas.
        """
        producto = df[columna] * df["sessionId"]
        return (producto - producto.round()).abs() > 1e-6

    es_movil = df["device.deviceCategory"] != "desktop"
    so_movil = df["device.operatingSystem"].isin(SO_MOVILES)
    reglas = {
        "device.isMobile distinto de 0 o 1": ~df["device.isMobile"].isin([0, 1]),
        "dispositivo y sistema operativo no calzan": es_movil != so_movil,
        "canal Organic Search con medio cpc": (df["channelGrouping"] == "Organic Search")
        & (df["trafficSource.medium"] == "cpc"),
        "bounce_prop x sessionId no da un entero": no_entero("bounce_prop"),
        "weekend_prop x sessionId no da un entero": no_entero("weekend_prop"),
    }
    return pd.DataFrame({"filas": {regla: int(m.sum()) for regla, m in reglas.items()}})


def generar_eda(df: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Ejecuta todo el análisis.

    Parameters
    ----------
    df : pd.DataFrame
        Dataset.

    Returns
    -------
    dict[str, pd.DataFrame]
        Cuadros por título.
    """
    numericas = correlacion_numericas(df)
    categoricas = correlacion_categoricas(df)
    return {
        "1. Dimensiones": dimensiones(df),
        "2. Nulos": nulos(df),
        "2. Categorías que parecen nulos": pseudo_nulos(df),
        "3. Tipos de datos": tipos_de_datos(df),
        "4. Filas duplicadas": duplicados(df),
        "4. Perfil más repetido": perfiles_repetidos(df),
        "5. Valores atípicos": atipicos(df),
        "6. Correlación de numéricas (Spearman)": numericas,
        "6. Pares altos: numéricas": pares_altos(numericas),
        "6. Correlación de categóricas y discretas (V de Cramér)": categoricas,
        "6. Pares altos: categóricas y discretas": pares_altos(categoricas),
        "7. Asimetría": asimetria(df),
        "8. Columnas con un valor dominante": valor_dominante(df),
        "8. Varianza de las numéricas": varianza(df),
        "9. Cardinalidad de las categóricas": cardinalidad(df),
        "10. Valores fuera de rango": valores_invalidos(df),
        "10. Inconsistencias entre columnas": inconsistencias(df),
    }


def main() -> None:
    """Muestra el análisis en la terminal."""
    parser = argparse.ArgumentParser(description="Análisis exploratorio del dataset.")
    parser.add_argument("csv", help="ruta del dataset, por ejemplo data/1_raw/data.csv")
    df = cargar_datos(parser.parse_args().csv)

    with pd.option_context(
        "display.max_columns", None,
        "display.max_rows", None,
        "display.max_colwidth", None,
        "display.width", 250,
        "display.float_format", "{:.2f}".format,
    ):
        for titulo, cuadro in generar_eda(df).items():
            print(f"\n=== {titulo} ===")
            print(cuadro if len(cuadro) else "Sin casos.")


if __name__ == "__main__":
    main()
