"""Entrena los modelos A y B y elige el número de grupos."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from kmodes.kprototypes import KPrototypes
from sklearn.cluster import KMeans
from sklearn.metrics import (
    adjusted_rand_score,
    calinski_harabasz_score,
    davies_bouldin_score,
    silhouette_score,
)

ID = "fullVisitorId"
NUMERICAS = ["frecuencia", "profundidad", "rebote"]
CATEGORICAS = ["canal", "es_movil"]
SEMILLA = 0
MUESTRA_SILHOUETTE = 3000
PARAMETROS_KMEANS = {"n_init": 10}
PARAMETROS_KPROTOTYPES = {"init": "Cao", "n_init": 3}

ESTABILIDAD_MINIMA = 0.80
TAMANO_MINIMO = 5.0


def cargar_features(ruta: str | Path) -> tuple[pd.Series, pd.DataFrame]:
    """Lee la tabla y separa el ID.

    Parameters
    ----------
    ruta : str | Path
        Ruta del CSV.

    Returns
    -------
    tuple[pd.Series, pd.DataFrame]
        ID y variables.
    """
    df = pd.read_csv(ruta, dtype={ID: str})
    return df[ID], df.drop(columns=ID)


def entrenar_kmeans(X: pd.DataFrame, k: int, semilla: int = SEMILLA) -> KMeans:
    """Entrena KMeans.

    Parameters
    ----------
    X : pd.DataFrame
        Tabla de features.
    k : int
        Número de grupos.
    semilla : int, optional
        Semilla aleatoria.

    Returns
    -------
    KMeans
        Modelo entrenado.
    """
    return KMeans(n_clusters=k, random_state=semilla, **PARAMETROS_KMEANS).fit(X[NUMERICAS])


def predecir_kmeans(modelo: KMeans, X: pd.DataFrame) -> np.ndarray:
    """Asigna grupos con KMeans.

    Parameters
    ----------
    modelo : KMeans
        Modelo entrenado.
    X : pd.DataFrame
        Tabla de features.

    Returns
    -------
    np.ndarray
        Grupo de cada visitante.
    """
    return modelo.predict(X[NUMERICAS])


def _matriz_mixta(X: pd.DataFrame) -> np.ndarray:
    """Une variables numéricas y categóricas.

    Parameters
    ----------
    X : pd.DataFrame
        Tabla de features.

    Returns
    -------
    np.ndarray
        Matriz para K-Prototypes.
    """
    return X[NUMERICAS + CATEGORICAS].to_numpy(dtype=object)


def _indices_categoricas() -> list[int]:
    """Ubica las columnas categóricas.

    Returns
    -------
    list[int]
        Posiciones.
    """
    return list(range(len(NUMERICAS), len(NUMERICAS) + len(CATEGORICAS)))


def entrenar_kprototypes(X: pd.DataFrame, k: int, semilla: int = SEMILLA) -> KPrototypes:
    """Entrena K-Prototypes.

    Parameters
    ----------
    X : pd.DataFrame
        Tabla de features.
    k : int
        Número de grupos.
    semilla : int, optional
        Semilla aleatoria.

    Returns
    -------
    KPrototypes
        Modelo entrenado.
    """
    modelo = KPrototypes(n_clusters=k, random_state=semilla, **PARAMETROS_KPROTOTYPES)
    return modelo.fit(_matriz_mixta(X), categorical=_indices_categoricas())


def predecir_kprototypes(modelo: KPrototypes, X: pd.DataFrame) -> np.ndarray:
    """Asigna grupos con K-Prototypes.

    Parameters
    ----------
    modelo : KPrototypes
        Modelo entrenado.
    X : pd.DataFrame
        Tabla de features.

    Returns
    -------
    np.ndarray
        Grupo de cada visitante.
    """
    return modelo.predict(_matriz_mixta(X), categorical=_indices_categoricas())


def distancia_gower(X: pd.DataFrame) -> np.ndarray:
    """Calcula la distancia de Gower.

    Parameters
    ----------
    X : pd.DataFrame
        Tabla de features.

    Returns
    -------
    np.ndarray
        Distancia entre cada par.
    """
    partes = []
    for c in NUMERICAS:
        x = X[c].to_numpy(dtype=float)
        partes.append(np.abs(x[:, None] - x[None, :]) / (x.max() - x.min()))
    for c in CATEGORICAS:
        x = X[c].to_numpy()
        partes.append((x[:, None] != x[None, :]).astype(float))
    return np.mean(partes, axis=0)


def estabilidad(
    X: pd.DataFrame,
    etiquetas: np.ndarray,
    entrenar,
    predecir,
    k: int,
    repeticiones: int = 5,
    fraccion: float = 0.8,
) -> float:
    """Mide si los grupos se repiten con submuestras.

    Parameters
    ----------
    X : pd.DataFrame
        Tabla de features.
    etiquetas : np.ndarray
        Grupo de cada visitante.
    entrenar : callable
        Función de entrenamiento.
    predecir : callable
        Función de predicción.
    k : int
        Número de grupos.
    repeticiones : int, optional
        Número de submuestras.
    fraccion : float, optional
        Tamaño de cada submuestra.

    Returns
    -------
    float
        ARI medio.
    """
    rng = np.random.default_rng(SEMILLA)
    valores = []
    for r in range(repeticiones):
        idx = rng.choice(len(X), int(len(X) * fraccion), replace=False)
        modelo = entrenar(X.iloc[idx], k, semilla=r + 1)
        valores.append(adjusted_rand_score(etiquetas, predecir(modelo, X)))
    return float(np.mean(valores))


def tamano_minimo(etiquetas: np.ndarray) -> float:
    """Calcula el tamaño del grupo más pequeño.

    Parameters
    ----------
    etiquetas : np.ndarray
        Grupo de cada visitante.

    Returns
    -------
    float
        Porcentaje de visitantes.
    """
    return float(np.bincount(etiquetas).min() / len(etiquetas) * 100)


def _muestra(n: int) -> np.ndarray:
    """Elige filas al azar para el silhouette.

    Parameters
    ----------
    n : int
        Total de filas.

    Returns
    -------
    np.ndarray
        Posiciones elegidas.
    """
    return np.random.default_rng(SEMILLA).choice(n, min(MUESTRA_SILHOUETTE, n), replace=False)


def evaluar_a(X: pd.DataFrame, ks: range) -> tuple[pd.DataFrame, dict[int, np.ndarray]]:
    """Evalúa el modelo A para cada k.

    Parameters
    ----------
    X : pd.DataFrame
        Tabla de features.
    ks : range
        Valores de k a probar.

    Returns
    -------
    tuple[pd.DataFrame, dict[int, np.ndarray]]
        Criterios y grupos por k.
    """
    idx, filas, etiquetas = _muestra(len(X)), [], {}
    for k in ks:
        modelo = entrenar_kmeans(X, k)
        e = modelo.labels_
        etiquetas[k] = e
        filas.append(
            {
                "k": k,
                "inercia": modelo.inertia_,
                "silhouette": silhouette_score(X[NUMERICAS].iloc[idx], e[idx]),
                "davies_bouldin": davies_bouldin_score(X[NUMERICAS], e),
                "calinski_harabasz": calinski_harabasz_score(X[NUMERICAS], e),
                "estabilidad": estabilidad(X, e, entrenar_kmeans, predecir_kmeans, k),
                "tamano_minimo_%": tamano_minimo(e),
            }
        )
    return pd.DataFrame(filas).set_index("k"), etiquetas


def evaluar_b(X: pd.DataFrame, ks: range) -> tuple[pd.DataFrame, dict[int, np.ndarray]]:
    """Evalúa el modelo B para cada k.

    Parameters
    ----------
    X : pd.DataFrame
        Tabla de features.
    ks : range
        Valores de k a probar.

    Returns
    -------
    tuple[pd.DataFrame, dict[int, np.ndarray]]
        Criterios y grupos por k.
    """
    idx = _muestra(len(X))
    gower = distancia_gower(X.iloc[idx])
    filas, etiquetas = [], {}
    for k in ks:
        modelo = entrenar_kprototypes(X, k)
        e = modelo.labels_
        etiquetas[k] = e
        filas.append(
            {
                "k": k,
                "costo": modelo.cost_,
                "silhouette_gower": silhouette_score(gower, e[idx], metric="precomputed"),
                "estabilidad": estabilidad(X, e, entrenar_kprototypes, predecir_kprototypes, k),
                "tamano_minimo_%": tamano_minimo(e),
            }
        )
    return pd.DataFrame(filas).set_index("k"), etiquetas


def reduccion_codo(error: pd.Series) -> pd.Series:
    """Calcula cuánto baja el error con cada k.

    Parameters
    ----------
    error : pd.Series
        Inercia o costo por k.

    Returns
    -------
    pd.Series
        Baja en porcentaje.
    """
    return (-error.pct_change() * 100).rename("baja_del_error_%")


def elegir_k(criterios: pd.DataFrame, error: str) -> int:
    """Elige k por el codo entre los k válidos.

    Parameters
    ----------
    criterios : pd.DataFrame
        Criterios por k.
    error : str
        Columna del error.

    Returns
    -------
    int
        k elegido.
    """
    baja = -criterios[error].pct_change()
    caida_de_ganancia = baja - baja.shift(-1)
    validos = (criterios["estabilidad"] >= ESTABILIDAD_MINIMA) & (
        criterios["tamano_minimo_%"] >= TAMANO_MINIMO
    )
    candidatos = caida_de_ganancia[validos].dropna()
    if candidatos.empty:
        raise ValueError("Ningún k cumple los mínimos de estabilidad y tamaño.")
    return int(candidatos.idxmax())


def perfilar(limpio: pd.DataFrame, ids: pd.Series, etiquetas: np.ndarray) -> pd.DataFrame:
    """Describe cada grupo en unidades reales.

    Parameters
    ----------
    limpio : pd.DataFrame
        Dataset limpio.
    ids : pd.Series
        ID de cada visitante.
    etiquetas : np.ndarray
        Grupo de cada visitante.

    Returns
    -------
    pd.DataFrame
        Perfil por grupo.
    """
    d = limpio.set_index(ID).loc[ids].assign(grupo=etiquetas)
    perfil = d.groupby("grupo").agg(
        visitantes=("sessionId", "size"),
        sesiones=("sessionId", "median"),
        paginas=("totals.pageviews", "median"),
        rebote_medio=("bounce_prop", "mean"),
        movil_pct=("device.deviceCategory", lambda s: (s == "movil").mean() * 100),
    )
    perfil.insert(1, "%", perfil["visitantes"] / len(d) * 100)
    canales = pd.crosstab(d["grupo"], d["channelGrouping"], normalize="index") * 100
    return perfil.join(canales.add_prefix("canal_").add_suffix("_%"))


def main() -> None:
    """Entrena, compara y guarda los resultados."""
    parser = argparse.ArgumentParser(description="Entrena los modelos A y B y elige k.")
    parser.add_argument("--a", default="data/3_processed/feature_table_a.csv")
    parser.add_argument("--b", default="data/3_processed/feature_table_b.csv")
    parser.add_argument("--limpio", default="data/2_cleaned/data.csv")
    parser.add_argument("--salida", default="data/4_clusters")
    parser.add_argument("--k-min", type=int, default=2)
    parser.add_argument("--k-max", type=int, default=8)
    args = parser.parse_args()

    ks = range(args.k_min, args.k_max + 1)
    limpio = pd.read_csv(args.limpio, dtype={ID: str})
    ids_a, X_a = cargar_features(args.a)
    ids_b, X_b = cargar_features(args.b)
    if not ids_a.equals(ids_b):
        raise ValueError("Las tablas de features A y B deben tener los mismos visitantes y orden.")

    criterios_a, etiquetas_a = evaluar_a(X_a, ks)
    criterios_a = criterios_a.join(reduccion_codo(criterios_a["inercia"]))
    criterios_b, etiquetas_b = evaluar_b(X_b, ks)
    criterios_b = criterios_b.join(reduccion_codo(criterios_b["costo"]))
    k_a = elegir_k(criterios_a, "inercia")
    k_b = elegir_k(criterios_b, "costo")

    acuerdo = pd.DataFrame(
        {"ARI entre A y B": [adjusted_rand_score(etiquetas_a[k], etiquetas_b[k]) for k in ks]},
        index=pd.Index(ks, name="k"),
    )

    salida = Path(args.salida)
    salida.mkdir(parents=True, exist_ok=True)
    criterios_a.to_csv(salida / "criterios_a.csv")
    criterios_b.to_csv(salida / "criterios_b.csv")
    pd.DataFrame({ID: ids_a, "grupo_a": etiquetas_a[k_a], "grupo_b": etiquetas_b[k_b]}).to_csv(
        salida / "grupos.csv", index=False
    )

    with pd.option_context(
        "display.float_format", "{:.3f}".format, "display.width", 250, "display.max_columns", None
    ):
        print("=== Modelo A: KMeans ===", criterios_a, sep="\n")
        print(f"\nk elegido para A: {k_a}", perfilar(limpio, ids_a, etiquetas_a[k_a]), sep="\n")
        print("\n=== Modelo B: K-Prototypes ===", criterios_b, sep="\n")
        print(f"\nk elegido para B: {k_b}", perfilar(limpio, ids_b, etiquetas_b[k_b]), sep="\n")
        print("\n=== Acuerdo entre A y B con el mismo k ===", acuerdo, sep="\n")
    print(f"\nResultados guardados en {salida}")


if __name__ == "__main__":
    main()
