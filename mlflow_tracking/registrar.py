"""Registra en MLflow los experimentos ya ejecutados."""

import argparse
from collections.abc import Callable
from functools import partial
from pathlib import Path

from mlflow_tracking.config import Configuracion
from mlflow_tracking.registro import (
    conectar,
    registrar_experimento,
    registrar_modelo_final,
    ya_registrado,
)
from mlflow_tracking.resultados import Rutas, cargar_todo


def crear_tareas(rutas: Rutas, config: Configuracion) -> list[tuple[str, str, Callable]]:
    """Prepara un registro por cada run principal.

    Parameters
    ----------
    rutas : Rutas
        Archivos del modelado.
    config : Configuracion
        Destino del registro.

    Returns
    -------
    list[tuple[str, str, Callable]]
        Nombre, huella y función de cada registro.
    """
    resultados, final, ari = cargar_todo(rutas)
    tareas = [
        (
            f"modelo-{r.especificacion.letra}",
            r.huella,
            partial(registrar_experimento, r, ari_a_b=ari),
        )
        for r in resultados
    ]
    registrar_final = partial(
        registrar_modelo_final, final, modelo_registrado=config.modelo_registrado
    )
    return [*tareas, ("pipeline-a", final.huella, registrar_final)]


def main() -> None:
    """Registra los runs que falten."""
    parser = argparse.ArgumentParser(description="Registra en MLflow la etapa de modelado.")
    parser.add_argument("--datos", type=Path, default=Rutas.datos)
    parser.add_argument("--artefactos", type=Path, default=Rutas.artefactos)
    parser.add_argument("--forzar", action="store_true", help="registra aunque ya exista")
    args = parser.parse_args()

    config = Configuracion.desde_entorno()
    tareas = crear_tareas(Rutas(args.datos, args.artefactos), config)
    conectar(config)
    for nombre, huella, registrar in tareas:
        if not args.forzar and ya_registrado(config, nombre, huella):
            print(f"{nombre}: sin cambios, se omite")
            continue
        registrar(nombre=nombre)
        print(f"{nombre}: registrado")


if __name__ == "__main__":
    main()
