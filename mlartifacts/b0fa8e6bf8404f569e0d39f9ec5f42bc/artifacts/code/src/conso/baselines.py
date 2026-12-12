"""Baselines naïves et statistiques (SARIMA, SARIMAX)."""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd

from .features import TARGET, H
from .protocol import Forecaster


class NaiveLast(Forecaster):
    """Dernière valeur connue (23 h la veille), répétée 24 fois."""

    name = "Naïve : dernière valeur"

    def predict(self, frame: pd.DataFrame, start: int) -> np.ndarray:
        return np.repeat(frame[TARGET].to_numpy()[start - 1], H)


class NaiveSeasonal(Forecaster):
    """Même heure il y a ``lag`` heures (24 : la veille, 168 : la semaine précédente)."""

    def __init__(self, lag: int = 24):
        self.lag = lag
        self.name = {24: "Naïve : même heure la veille", 168: "Naïve : même heure J-7"}.get(
            lag, f"Naïve {lag} h"
        )

    def predict(self, frame: pd.DataFrame, start: int) -> np.ndarray:
        y = frame[TARGET].to_numpy()
        return y[start - self.lag : start - self.lag + H].copy()


class SarimaxForecaster(Forecaster):
    """SARIMA(X) estimé sur les ``n_fit`` dernières heures du train, puis mis à jour chaque jour.

    Comme au TP3 : une estimation par pli (une série de 13 ans ne s'estime pas en un temps
    raisonnable), puis chaque jour ``res.apply`` sur les ``n_fit`` heures précédentes, sans
    ré-estimer les paramètres, et prévision de 24 h avec les exogènes connues (température prévue,
    jour férié).
    """

    def __init__(
        self,
        order: tuple[int, int, int] = (1, 0, 1),
        seasonal: tuple[int, int, int, int] = (1, 1, 1, 24),
        exog_cols: list[str] | None = None,
        n_fit: int = 24 * 21,
        name: str | None = None,
    ):
        self.order, self.seasonal, self.n_fit = order, seasonal, n_fit
        self.exog_cols = exog_cols or []
        self.name = name or ("SARIMAX + " + ", ".join(self.exog_cols) if self.exog_cols else "SARIMA")
        self.params: np.ndarray | None = None
        self.aic: float | None = None

    def _model(self, y: np.ndarray, X: np.ndarray | None):
        from statsmodels.tsa.statespace.sarimax import SARIMAX

        return SARIMAX(
            y,
            exog=X,
            order=self.order,
            seasonal_order=self.seasonal,
            enforce_stationarity=False,
            enforce_invertibility=False,
        )

    def _exog(self, frame: pd.DataFrame, a: int, b: int) -> np.ndarray | None:
        return frame[self.exog_cols].to_numpy(float)[a:b] if self.exog_cols else None

    def fit(self, train: pd.DataFrame) -> None:
        n = len(train)
        y = train[TARGET].to_numpy(float)[n - self.n_fit :]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            res = self._model(y, self._exog(train, n - self.n_fit, n)).fit(disp=False, maxiter=200)
        self.params, self.aic = res.params, float(res.aic)
        self.res_ = res

    def predict(self, frame: pd.DataFrame, start: int) -> np.ndarray:
        a = start - self.n_fit
        y = frame[TARGET].to_numpy(float)[a:start]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            res = self._model(y, self._exog(frame, a, start)).filter(self.params)
            fc = res.get_forecast(H, exog=self._exog(frame, start, start + H))
        return np.asarray(fc.predicted_mean, dtype=float)
