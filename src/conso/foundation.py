"""Modèles de fondation en zéro-shot (Chronos-3, Timestral) dans le protocole commun.

Aucun entraînement : ``fit`` ne fait que charger les poids. Chaque journée est prévue seule, à
minuit, à partir des ``context_hours`` heures précédentes et des covariables connues des 24 heures à
prévoir (température prévue, calendrier) : les mêmes informations que nos réseaux.

Environnement séparé (``.venv-fm``) : Chronos-3 demande ``chronos-forecasting>=3``, incompatible
avec AutoGluon 1.6.3 (``<2.4``).
"""

from __future__ import annotations

from functools import lru_cache

import numpy as np
import pandas as pd

from .features import CALENDAR_COLS, TARGET, TEMP_COLS, H
from .protocol import Forecaster

COVARIATES = TEMP_COLS + CALENDAR_COLS


@lru_cache(maxsize=4)
def _chronos3(model_id: str):
    import torch
    from chronos import Chronos3Pipeline

    return Chronos3Pipeline.from_pretrained(
        model_id, device_map="cuda" if torch.cuda.is_available() else "cpu"
    )


@lru_cache(maxsize=4)
def _timestral(model_id: str):
    import torch
    from timestral import TimestralForecaster

    return TimestralForecaster.from_pretrained(
        model_id, device="cuda" if torch.cuda.is_available() else "cpu"
    )


class Chronos3ZeroShot(Forecaster):
    """Chronos-3 (Amazon), covariables passées et futures, médiane des quantiles."""

    def __init__(
        self,
        model_id: str = "amazon/chronos-3-small",
        context_hours: int = 2048,
        use_covariates: bool = True,
        name: str | None = None,
    ):
        self.model_id, self.context_hours, self.use_covariates = model_id, context_hours, use_covariates
        short = model_id.split("/")[-1]
        self.name = name or f"{short} zéro-shot" + ("" if use_covariates else " sans covariables")

    def fit(self, train: pd.DataFrame) -> None:
        self.pipe = _chronos3(self.model_id)

    def _long(self, rows: pd.DataFrame, with_target: bool) -> pd.DataFrame:
        cols = COVARIATES if self.use_covariates else []
        df = rows[cols + ([TARGET] if with_target else [])].copy()
        df.insert(0, "timestamp", rows.index.tz_convert("UTC").tz_localize(None))
        df.insert(0, "id", "france")
        return df.rename(columns={TARGET: "target"}).reset_index(drop=True)

    def predict(self, frame: pd.DataFrame, start: int) -> np.ndarray:
        ctx = self._long(frame.iloc[max(0, start - self.context_hours) : start], True)
        fut = self._long(frame.iloc[start : start + H], False) if self.use_covariates else None
        pred = self.pipe.predict_df(
            ctx,
            future_df=fut,
            id_column="id",
            timestamp_column="timestamp",
            target="target",
            prediction_length=H,
            quantile_levels=[0.1, 0.5, 0.9],
            cross_learning=False,
            freq="h",
        )
        col = "0.5" if "0.5" in pred.columns else "predictions"
        return pred[col].to_numpy(np.float64)


class TimestralZeroShot(Forecaster):
    """Timestral (Mistral AI), covariables connues sur le contexte et l'horizon, quantile 0,5."""

    def __init__(
        self,
        model_id: str = "mistralai/Timestral-28M",
        context_hours: int = 2048,
        use_covariates: bool = True,
        name: str | None = None,
    ):
        self.model_id, self.context_hours, self.use_covariates = model_id, context_hours, use_covariates
        short = model_id.split("/")[-1]
        self.name = name or f"{short} zéro-shot" + ("" if use_covariates else " sans covariables")

    def fit(self, train: pd.DataFrame) -> None:
        self.model = _timestral(self.model_id)

    def predict(self, frame: pd.DataFrame, start: int) -> np.ndarray:
        a = max(0, start - self.context_hours)
        context = frame[TARGET].to_numpy(np.float32)[a:start]
        known = None
        if self.use_covariates:
            known = frame[COVARIATES].to_numpy(np.float32)[a : start + H].T[None]  # (1, C, T + 24)
        fc = self.model.forecast(context, prediction_length=H, known_covariates=known)
        med = fc.median
        med = med.detach().cpu().numpy() if hasattr(med, "detach") else np.asarray(med)
        return med.reshape(-1)[-H:].astype(np.float64)
