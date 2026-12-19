"""Transformadores de scikit-learn propios."""

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin


class RecortePercentil(TransformerMixin, BaseEstimator):
    """Recorta cada columna en un percentil.

    Parameters
    ----------
    percentil : float
        Percentil del recorte.
    """

    def __init__(self, percentil: float = 0.99):
        """Guarda el percentil.

        Parameters
        ----------
        percentil : float, optional
            Percentil del recorte.
        """
        self.percentil = percentil

    def fit(self, X, y=None):
        """Aprende el límite de cada columna.

        Parameters
        ----------
        X : array-like
            Datos.
        y : None, optional
            No se usa.

        Returns
        -------
        RecortePercentil
            Transformador ajustado.
        """
        X = pd.DataFrame(X)
        self.limites_ = X.quantile(self.percentil, interpolation="lower").to_numpy()
        self.feature_names_in_ = X.columns.to_numpy(dtype=object)
        self.n_features_in_ = X.shape[1]
        return self

    def transform(self, X):
        """Aplica el recorte.

        Parameters
        ----------
        X : array-like
            Datos.

        Returns
        -------
        np.ndarray
            Datos recortados.
        """
        datos = X.to_numpy(dtype=float) if isinstance(X, pd.DataFrame) else np.asarray(X, float)
        return np.minimum(datos, self.limites_)

    def get_feature_names_out(self, input_features=None):
        """Devuelve los nombres de las columnas.

        Parameters
        ----------
        input_features : None, optional
            No se usa.

        Returns
        -------
        np.ndarray
            Nombres.
        """
        return self.feature_names_in_


class Renombrar(TransformerMixin, BaseEstimator):
    """Cambia el nombre de las columnas.

    Parameters
    ----------
    mapeo : dict
        Nombre nuevo de cada columna.
    """

    def __init__(self, mapeo: dict[str, str] | None = None):
        """Guarda el mapeo.

        Parameters
        ----------
        mapeo : dict[str, str] | None, optional
            Nombre nuevo de cada columna.
        """
        self.mapeo = mapeo

    def fit(self, X, y=None):
        """Guarda las columnas de entrada.

        Parameters
        ----------
        X : pd.DataFrame
            Datos.
        y : None, optional
            No se usa.

        Returns
        -------
        Renombrar
            Transformador ajustado.
        """
        self.feature_names_in_ = np.asarray(X.columns, dtype=object)
        self.n_features_in_ = X.shape[1]
        return self

    def transform(self, X):
        """Renombra las columnas.

        Parameters
        ----------
        X : pd.DataFrame
            Datos.

        Returns
        -------
        pd.DataFrame
            Datos renombrados.
        """
        return X.rename(columns=self.mapeo)

    def get_feature_names_out(self, input_features=None):
        """Devuelve los nombres nuevos.

        Parameters
        ----------
        input_features : None, optional
            No se usa.

        Returns
        -------
        np.ndarray
            Nombres.
        """
        return np.array([self.mapeo.get(n, n) for n in self.feature_names_in_], dtype=object)
