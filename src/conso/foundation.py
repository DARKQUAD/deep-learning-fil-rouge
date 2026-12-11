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


@lru_cache(maxsize=2)
def _tirex2(model_id: str):
    import os

    os.environ.setdefault("TORCHDYNAMO_DISABLE", "1")  # torch.compile/Triton indisponible sous Windows
    import torch
    from tirex2 import load_model

    return load_model(model_id, device="cuda" if torch.cuda.is_available() else "cpu")


@lru_cache(maxsize=2)
def _t0(model_id: str):
    import torch
    from t0.torch.model.model import T0Forecaster

    return T0Forecaster.from_pretrained(model_id).eval().to("cuda" if torch.cuda.is_available() else "cpu")


class _ArrayZeroShot(Forecaster):
    """Base des modèles qui prennent des tableaux : contexte (T,) et covariables (C, T + 24)."""

    default_id = ""

    def __init__(
        self,
        model_id: str | None = None,
        context_hours: int = 2048,
        use_covariates: bool = True,
        name: str | None = None,
    ):
        self.model_id = model_id or self.default_id
        self.context_hours, self.use_covariates = context_hours, use_covariates
        short = self.model_id.split("/")[-1]
        self.name = name or f"{short} zéro-shot" + ("" if use_covariates else " sans covariables")

    def _arrays(self, frame: pd.DataFrame, start: int) -> tuple[np.ndarray, np.ndarray | None]:
        a = max(0, start - self.context_hours)
        context = frame[TARGET].to_numpy(np.float32)[a:start]
        cov = frame[COVARIATES].to_numpy(np.float32)[a : start + H].T if self.use_covariates else None
        return context, cov


class TiRex2ZeroShot(_ArrayZeroShot):
    """TiRex-2 (NX-AI, xLSTM récurrent), covariables futures connues, quantile 0,5 parmi 9."""

    default_id = "NX-AI/TiRex-2"

    def fit(self, train: pd.DataFrame) -> None:
        self.model = _tirex2(self.model_id)

    def predict(self, frame: pd.DataFrame, start: int) -> np.ndarray:
        import torch
        from tirex2 import TimeseriesType

        context, cov = self._arrays(frame, start)
        ts = TimeseriesType(
            target=torch.from_numpy(context)[None],
            past_covariates=None,
            future_covariates=None if cov is None else torch.from_numpy(cov),
        )
        q = self.model.forecast([ts], prediction_length=H, output_type="numpy")[0]  # (1, 9, 24)
        return np.asarray(q)[0, q.shape[1] // 2].astype(np.float64)


class T0ZeroShot(_ArrayZeroShot):
    """T0 (The Forecasting Company, t0-gamma), covariables connues sur le contexte et l'horizon."""

    default_id = "theforecastingcompany/t0-gamma"

    def fit(self, train: pd.DataFrame) -> None:
        self.model = _t0(self.model_id)

    def predict(self, frame: pd.DataFrame, start: int) -> np.ndarray:
        context, cov = self._arrays(frame, start)
        f = self.model.predict(context[None], H, future_covariates=None if cov is None else cov[None])
        return f.median.detach().cpu().numpy().reshape(-1)[-H:].astype(np.float64)
