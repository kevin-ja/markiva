"""Lectura de los resultados de la etapa de modelado."""

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import adjusted_rand_score
from sklearn.pipeline import Pipeline

from modeling import (
    CATEGORICAS,
    ESTABILIDAD_MINIMA,
    ID,
    MUESTRA_SILHOUETTE,
    NUMERICAS,
    PARAMETROS_KMEANS,
    PARAMETROS_KPROTOTYPES,
    SEMILLA,
    TAMANO_MINIMO,
    cargar_features,
    elegir_k,
    perfilar,
)


@dataclass(frozen=True)
class Rutas:
    """Archivos que genera el modelado.

    Parameters
    ----------
    datos : Path
        Carpeta de datos.
    artefactos : Path
        Carpeta del modelo final.
    """

    datos: Path = Path("data")
    artefactos: Path = Path("artifacts")

    @property
    def limpio(self) -> Path:
        """Dataset limpio.

        Returns
        -------
        Path
            Ruta del CSV.
        """
        return self.datos / "2_cleaned" / "data.csv"

    @property
    def grupos(self) -> Path:
        """Grupo de cada visitante.

        Returns
        -------
        Path
            Ruta del CSV.
        """
        return self.datos / "4_clusters" / "grupos.csv"

    @property
    def pipeline(self) -> Path:
        """Pipeline entrenado.

        Returns
        -------
        Path
            Ruta del joblib.
        """
        return self.artefactos / "pipeline_a.joblib"

    @property
    def metadatos(self) -> Path:
        """Metadatos del pipeline.

        Returns
        -------
        Path
            Ruta del JSON.
        """
        return self.artefactos / "pipeline_a.json"

    def features(self, modelo: str) -> Path:
        """Tabla de features de un modelo.

        Parameters
        ----------
        modelo : str
            Letra del modelo.

        Returns
        -------
        Path
            Ruta del CSV.
        """
        return self.datos / "3_processed" / f"feature_table_{modelo}.csv"

    def criterios(self, modelo: str) -> Path:
        """Criterios por k de un modelo.

        Parameters
        ----------
        modelo : str
            Letra del modelo.

        Returns
        -------
        Path
            Ruta del CSV.
        """
        return self.datos / "4_clusters" / f"criterios_{modelo}.csv"


@dataclass(frozen=True)
class Especificacion:
    """Definición de un modelo comparado.

    Parameters
    ----------
    letra : str
        Letra del modelo.
    algoritmo : str
        Nombre del algoritmo.
    error : str
        Columna del error.
    variables : tuple[str, ...]
        Variables de entrada.
    hiperparametros : dict
        Parámetros del algoritmo.
    """

    letra: str
    algoritmo: str
    error: str
    variables: tuple[str, ...]
    hiperparametros: dict


ESPECIFICACIONES = (
    Especificacion("a", "KMeans", "inercia", tuple(NUMERICAS), PARAMETROS_KMEANS),
    Especificacion(
        "b", "KPrototypes", "costo", tuple(NUMERICAS + CATEGORICAS), PARAMETROS_KPROTOTYPES
    ),
)


@dataclass(frozen=True)
class ResultadoModelo:
    """Resultado de un modelo para todos los k.

    Parameters
    ----------
    especificacion : Especificacion
        Definición del modelo.
    features : pd.DataFrame
        Tabla de features sin ID.
    criterios : pd.DataFrame
        Criterios por k.
    k_elegido : int
        Número de grupos elegido.
    perfil : pd.DataFrame
        Perfil de los grupos elegidos.
    origen : Path
        Ruta de la tabla de features.
    huella : str
        Identificador del contenido.
    """

    especificacion: Especificacion
    features: pd.DataFrame
    criterios: pd.DataFrame
    k_elegido: int
    perfil: pd.DataFrame
    origen: Path
    huella: str

    @property
    def parametros(self) -> dict:
        """Parámetros comunes a todos los k.

        Returns
        -------
        dict
            Parámetros.
        """
        return {
            "algoritmo": self.especificacion.algoritmo,
            "variables": ",".join(self.especificacion.variables),
            "semilla": SEMILLA,
            **self.especificacion.hiperparametros,
        }

    @property
    def regla(self) -> dict:
        """Parámetros de la evaluación y elección de k.

        Returns
        -------
        dict
            Parámetros.
        """
        return {
            "k_min": int(self.criterios.index.min()),
            "k_max": int(self.criterios.index.max()),
            "k_elegido": self.k_elegido,
            "estabilidad_minima": ESTABILIDAD_MINIMA,
            "tamano_minimo_pct": TAMANO_MINIMO,
            "muestra_silhouette": MUESTRA_SILHOUETTE,
        }


@dataclass(frozen=True)
class ModeloFinal:
    """Pipeline elegido.

    Parameters
    ----------
    pipeline : Pipeline
        Pipeline entrenado.
    metadatos : dict
        Parámetros y versiones.
    entrada : pd.DataFrame
        Columnas que usa el pipeline.
    grupos : np.ndarray
        Grupo de cada visitante.
    metricas : dict[str, float]
        Criterios del k elegido.
    huella : str
        Identificador del contenido.
    """

    pipeline: Pipeline
    metadatos: dict
    entrada: pd.DataFrame
    grupos: np.ndarray
    metricas: dict[str, float]
    huella: str


def calcular_huella(*rutas: Path) -> str:
    """Resume el contenido de varios archivos.

    Parameters
    ----------
    *rutas : Path
        Archivos.

    Returns
    -------
    str
        SHA-256 abreviado.
    """
    resumen = hashlib.sha256()
    for ruta in rutas:
        resumen.update(hashlib.sha256(ruta.read_bytes()).digest())
    return resumen.hexdigest()[:16]


def verificar(rutas: Rutas) -> None:
    """Comprueba que existan todos los archivos.

    Parameters
    ----------
    rutas : Rutas
        Archivos del modelado.
    """
    necesarias = [rutas.limpio, rutas.grupos, rutas.pipeline, rutas.metadatos]
    for e in ESPECIFICACIONES:
        necesarias += [rutas.features(e.letra), rutas.criterios(e.letra)]
    faltantes = [str(r) for r in necesarias if not r.is_file()]
    if faltantes:
        raise FileNotFoundError(
            f"Ejecuta antes el modelado y el pipeline. Faltan: {', '.join(faltantes)}"
        )


def cargar_resultado(
    especificacion: Especificacion, rutas: Rutas, limpio: pd.DataFrame, grupos: pd.DataFrame
) -> ResultadoModelo:
    """Reúne los resultados de un modelo.

    Parameters
    ----------
    especificacion : Especificacion
        Definición del modelo.
    rutas : Rutas
        Archivos del modelado.
    limpio : pd.DataFrame
        Dataset limpio.
    grupos : pd.DataFrame
        Grupo de cada visitante.

    Returns
    -------
    ResultadoModelo
        Resultados.
    """
    letra = especificacion.letra
    origen, ruta_criterios = rutas.features(letra), rutas.criterios(letra)
    ids, features = cargar_features(origen)
    if not ids.equals(grupos[ID]):
        raise ValueError(f"{origen} y {rutas.grupos} no tienen los mismos visitantes.")
    criterios = pd.read_csv(ruta_criterios, index_col="k")
    k = elegir_k(criterios, especificacion.error)
    etiquetas = grupos[f"grupo_{letra}"].to_numpy()
    if len(np.unique(etiquetas)) != k:
        raise ValueError(f"{rutas.grupos} no corresponde a k={k} en el modelo {letra.upper()}.")
    return ResultadoModelo(
        especificacion=especificacion,
        features=features,
        criterios=criterios.rename(columns=lambda c: c.replace("%", "pct")),
        k_elegido=k,
        perfil=perfilar(limpio, ids, etiquetas),
        origen=origen,
        huella=calcular_huella(origen, ruta_criterios, rutas.grupos, rutas.limpio),
    )


def cargar_modelo_final(
    rutas: Rutas, limpio: pd.DataFrame, grupos: pd.DataFrame, resultado: ResultadoModelo
) -> ModeloFinal:
    """Carga el pipeline y comprueba que reproduzca el experimento.

    Parameters
    ----------
    rutas : Rutas
        Archivos del modelado.
    limpio : pd.DataFrame
        Dataset limpio.
    grupos : pd.DataFrame
        Grupo de cada visitante.
    resultado : ResultadoModelo
        Resultados del modelo A.

    Returns
    -------
    ModeloFinal
        Pipeline y su evaluación.
    """
    pipeline = joblib.load(rutas.pipeline)
    columnas = list(pipeline.named_steps["features"].named_steps["nombres"].mapeo)
    entrada = limpio[columnas].astype(float)
    prediccion = pipeline.predict(entrada)
    acuerdo = adjusted_rand_score(grupos["grupo_a"], prediccion)
    if not np.isclose(acuerdo, 1.0):
        raise ValueError(f"{rutas.pipeline} no reproduce los grupos de A (ARI {acuerdo:.3f}).")
    return ModeloFinal(
        pipeline=pipeline,
        metadatos=json.loads(rutas.metadatos.read_text(encoding="utf-8")),
        entrada=entrada,
        grupos=prediccion,
        metricas={
            **resultado.criterios.loc[resultado.k_elegido].dropna().to_dict(),
            "ari_con_experimento": acuerdo,
        },
        huella=calcular_huella(rutas.pipeline, rutas.metadatos, rutas.limpio),
    )


def cargar_todo(rutas: Rutas) -> tuple[list[ResultadoModelo], ModeloFinal, float]:
    """Carga los experimentos y el modelo final.

    Parameters
    ----------
    rutas : Rutas
        Archivos del modelado.

    Returns
    -------
    tuple[list[ResultadoModelo], ModeloFinal, float]
        Experimentos, modelo final y ARI entre A y B.
    """
    verificar(rutas)
    limpio = pd.read_csv(rutas.limpio, dtype={ID: str})
    grupos = pd.read_csv(rutas.grupos, dtype={ID: str})
    resultados = [cargar_resultado(e, rutas, limpio, grupos) for e in ESPECIFICACIONES]
    final = cargar_modelo_final(rutas, limpio, grupos, resultados[0])
    return resultados, final, adjusted_rand_score(grupos["grupo_a"], grupos["grupo_b"])
