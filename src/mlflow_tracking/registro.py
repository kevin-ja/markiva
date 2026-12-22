"""Escritura de experimentos y modelos en MLflow."""

from pathlib import Path

import mlflow
import pandas as pd
from mlflow.models import infer_signature

import pipelines
from mlflow_tracking.config import Configuracion
from mlflow_tracking.resultados import ModeloFinal, ResultadoModelo

ETIQUETA_HUELLA = "huella"


def conectar(config: Configuracion) -> None:
    """Conecta con MLflow y activa el experimento.

    Parameters
    ----------
    config : Configuracion
        Destino del registro.
    """
    mlflow.set_tracking_uri(config.uri)
    mlflow.set_experiment(config.experimento)


def ya_registrado(config: Configuracion, nombre: str, huella: str) -> bool:
    """Busca un run terminado con el mismo contenido.

    Parameters
    ----------
    config : Configuracion
        Destino del registro.
    nombre : str
        Nombre del run.
    huella : str
        Identificador del contenido.

    Returns
    -------
    bool
        Si ya existe.
    """
    filtro = (
        f"attributes.run_name = '{nombre}' and attributes.status = 'FINISHED' "
        f"and tags.{ETIQUETA_HUELLA} = '{huella}'"
    )
    return bool(
        mlflow.search_runs(
            experiment_names=[config.experimento],
            filter_string=filtro,
            max_results=1,
            output_format="list",
        )
    )


def _registrar_k(resultado: ResultadoModelo, k: int, criterios: pd.Series) -> None:
    """Registra un valor de k como run hijo.

    Parameters
    ----------
    resultado : ResultadoModelo
        Resultados del modelo.
    k : int
        Número de grupos.
    criterios : pd.Series
        Criterios de ese k.
    """
    etiquetas = {
        "etapa": "busqueda_k",
        "modelo": resultado.especificacion.letra.upper(),
        "elegido": str(k == resultado.k_elegido).lower(),
    }
    nombre = f"modelo-{resultado.especificacion.letra}-k{k}"
    with mlflow.start_run(run_name=nombre, nested=True, tags=etiquetas):
        mlflow.log_params({**resultado.parametros, "k": k})
        mlflow.log_metrics(criterios.dropna().to_dict())


def registrar_experimento(resultado: ResultadoModelo, nombre: str, ari_a_b: float) -> None:
    """Registra un modelo con un run hijo por cada k.

    Parameters
    ----------
    resultado : ResultadoModelo
        Resultados del modelo.
    nombre : str
        Nombre del run.
    ari_a_b : float
        Acuerdo entre A y B con el k elegido.
    """
    etiquetas = {
        "etapa": "comparacion",
        "modelo": resultado.especificacion.letra.upper(),
        ETIQUETA_HUELLA: resultado.huella,
    }
    with mlflow.start_run(run_name=nombre, tags=etiquetas):
        mlflow.log_params({**resultado.parametros, **resultado.regla})
        mlflow.log_input(
            mlflow.data.from_pandas(
                resultado.features,
                source=resultado.origen.as_posix(),
                name=resultado.origen.stem,
            ),
            context="training",
        )
        mlflow.log_metrics(
            {
                **resultado.criterios.loc[resultado.k_elegido].dropna().to_dict(),
                "ari_a_b": ari_a_b,
            }
        )
        mlflow.log_text(resultado.criterios.to_csv(), "criterios.csv")
        mlflow.log_text(resultado.perfil.to_csv(), "perfil_grupos.csv")
        for k, criterios in resultado.criterios.iterrows():
            mlflow.log_metrics(
                {f"por_k/{c}": v for c, v in criterios.dropna().items()}, step=int(k)
            )
            _registrar_k(resultado, int(k), criterios)


def registrar_modelo_final(final: ModeloFinal, nombre: str, modelo_registrado: str) -> None:
    """Registra el pipeline elegido y crea una versión.

    Parameters
    ----------
    final : ModeloFinal
        Pipeline y su evaluación.
    nombre : str
        Nombre del run.
    modelo_registrado : str
        Nombre en el registro de modelos.
    """
    versiones = final.metadatos["versiones"]
    etiquetas = {"etapa": "modelo_final", "modelo": "A", ETIQUETA_HUELLA: final.huella}
    with mlflow.start_run(run_name=nombre, tags=etiquetas):
        mlflow.log_params(
            {
                "k": final.metadatos["k"],
                "semilla": final.metadatos["semilla"],
                "filas_entrenamiento": final.metadatos["filas_entrenamiento"],
            }
        )
        mlflow.log_metrics(final.metricas)
        mlflow.log_dict(final.metadatos, "pipeline_a.json")
        mlflow.sklearn.log_model(
            final.pipeline,
            name="pipeline",
            registered_model_name=modelo_registrado,
            signature=infer_signature(final.entrada, final.grupos),
            code_paths=[str(Path(pipelines.__file__).parent)],
            pip_requirements=[f"{p}=={v}" for p, v in versiones.items()],
            serialization_format="cloudpickle",
        )
