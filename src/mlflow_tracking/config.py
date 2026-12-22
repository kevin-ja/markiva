"""Configuración del registro en MLflow."""

import os
from dataclasses import dataclass

URI_LOCAL = "sqlite:///mlflow.db"
EXPERIMENTO = "segmentacion-visitantes"
MODELO_REGISTRADO = "segmentador-visitantes"


@dataclass(frozen=True)
class Configuracion:
    """Destino del registro.

    Parameters
    ----------
    uri : str
        Servidor o base de datos de MLflow.
    experimento : str
        Nombre del experimento.
    modelo_registrado : str
        Nombre en el registro de modelos.
    """

    uri: str
    experimento: str
    modelo_registrado: str

    @classmethod
    def desde_entorno(cls) -> "Configuracion":
        """Lee las variables de entorno.

        Returns
        -------
        Configuracion
            Configuración, local por defecto.
        """
        return cls(
            uri=os.getenv("MLFLOW_TRACKING_URI") or URI_LOCAL,
            experimento=os.getenv("MLFLOW_EXPERIMENT_NAME") or EXPERIMENTO,
            modelo_registrado=os.getenv("MLFLOW_MODELO_REGISTRADO") or MODELO_REGISTRADO,
        )
