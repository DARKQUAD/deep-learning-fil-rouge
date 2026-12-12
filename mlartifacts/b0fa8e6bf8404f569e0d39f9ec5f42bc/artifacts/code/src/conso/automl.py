"""AutoGluon dans le protocole commun : TabularPredictor (formulation directe) et TimeSeriesPredictor.

Les deux respectent la même interface que les autres méthodes : un entraînement par pli sur les
données antérieures au 1er du mois, une prévision par jour à minuit, consommation future masquée.
"""

from __future__ import annotations

import logging
import shutil
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

from .features import CALENDAR_COLS, TARGET, TEMP_COLS, H
from .protocol import Forecaster
from .tabular import direct_features, direct_target, midnight_starts


class AGTabularForecaster(Forecaster):
    """AutoGluon Tabular sur la formulation directe (une ligne par heure à prévoir).

    ``cible`` : ``niveau`` (consommation) ou ``ecart_veille`` (consommation - même heure la veille,
    rajoutée ensuite). La validation interne est chronologique (``tuning_data`` = derniers jours du
    train) sauf avec les presets à bagging, qui font leur propre validation croisée.
    """

    def __init__(
        self,
        presets: str = "medium_quality",
        time_limit: int = 180,
        years: float = 4.0,
        cible: str = "niveau",
        tuning_days: int = 28,
        num_gpus: int = 0,
        name: str | None = None,
        keep_dir: str | Path | None = None,
    ):
        self.presets, self.time_limit, self.years = presets, time_limit, years
        self.cible, self.tuning_days, self.num_gpus = cible, tuning_days, num_gpus
        self.name = name or f"AutoGluon Tabular ({presets}, {cible})"
        self.keep_dir = Path(keep_dir) if keep_dir else None
        self.leaderboard: pd.DataFrame | None = None

    def _y(self, frame: pd.DataFrame, starts: np.ndarray, X: pd.DataFrame) -> np.ndarray:
        y = direct_target(frame, starts)
        return y - X["lag24"].to_numpy() if self.cible == "ecart_veille" else y

    def fit(self, train: pd.DataFrame) -> None:
        from autogluon.tabular import TabularPredictor

        n = len(train)
        begin = max(0, n - int(self.years * 365.25 * 24))
        starts = midnight_starts(train, begin, n)
        bagged = self.presets in ("best_quality", "high_quality", "good_quality", "extreme_quality")
        split = len(starts) if bagged else len(starts) - self.tuning_days
        X = direct_features(train, starts)
        X["y"] = self._y(train, starts, X)
        tr, tu = X.iloc[: split * H], X.iloc[split * H :]
        self.path = Path(tempfile.mkdtemp(prefix="ag_tab_"))
        self.predictor = TabularPredictor(
            label="y", eval_metric="mean_absolute_error", path=str(self.path), verbosity=0
        )
        kwargs = dict(presets=self.presets, time_limit=self.time_limit, num_gpus=self.num_gpus)
        if not bagged:
            kwargs["tuning_data"] = tu
        self.predictor.fit(tr, **kwargs)
        self.leaderboard = self.predictor.leaderboard(silent=True)
        self.best_model = self.predictor.model_best

    def predict(self, frame: pd.DataFrame, start: int) -> np.ndarray:
        X = direct_features(frame, [start])
        out = self.predictor.predict(X).to_numpy(np.float64)
        return out + X["lag24"].to_numpy() if self.cible == "ecart_veille" else out

    def cleanup(self) -> None:
        if self.keep_dir is not None:
            shutil.copytree(self.path, self.keep_dir, dirs_exist_ok=True)
        shutil.rmtree(self.path, ignore_errors=True)


KNOWN_COVARIATES = TEMP_COLS + CALENDAR_COLS


def to_ts_frame(frame: pd.DataFrame, item: str = "france"):
    """TimeSeriesDataFrame à pas horaire régulier.

    Horodatage UTC sans fuseau : pas de trou ni de doublon au changement d'heure.
    """
    from autogluon.timeseries import TimeSeriesDataFrame

    df = frame[[TARGET, *KNOWN_COVARIATES]].copy()
    df["timestamp"] = frame.index.tz_convert("UTC").tz_localize(None)
    df["item_id"] = item
    df = df.rename(columns={TARGET: "target"})
    return TimeSeriesDataFrame.from_data_frame(
        df.reset_index(drop=True), id_column="item_id", timestamp_column="timestamp"
    )


class AGTimeSeriesForecaster(Forecaster):
    """AutoGluon TimeSeries (modèles statistiques, tabulaires, profonds et Chronos-2), covariables connues."""

    DEFAULT_HP = {
        "SeasonalNaive": {},
        "RecursiveTabular": {},
        "DirectTabular": {},
        "TemporalFusionTransformer": {},
        "Chronos2": [
            {"ag_args": {"name_suffix": "ZeroShot"}},
            {
                "ag_args": {"name_suffix": "SmallFineTuned"},
                "model_path": "autogluon/chronos-2-small",
                "fine_tune": True,
                "eval_during_fine_tune": True,
            },
        ],
    }

    def __init__(
        self,
        time_limit: int = 600,
        years: float = 3.0,
        hyperparameters: dict | None = None,
        num_val_windows: int = 7,
        name: str | None = None,
    ):
        self.time_limit, self.years, self.num_val_windows = time_limit, years, num_val_windows
        self.hyperparameters = hyperparameters or self.DEFAULT_HP
        self.name = name or "AutoGluon TimeSeries"
        self.leaderboard: pd.DataFrame | None = None

    def fit(self, train: pd.DataFrame) -> None:
        from autogluon.timeseries import TimeSeriesPredictor

        logging.getLogger("autogluon").setLevel(logging.WARNING)
        n = len(train)
        data = to_ts_frame(train.iloc[max(0, n - int(self.years * 365.25 * 24)) :])
        self.path = Path(tempfile.mkdtemp(prefix="ag_ts_"))
        self.predictor = TimeSeriesPredictor(
            prediction_length=H,
            target="target",
            known_covariates_names=KNOWN_COVARIATES,
            eval_metric="MAE",
            freq="h",
            path=str(self.path),
            verbosity=1,
        )
        self.predictor.fit(
            data,
            hyperparameters=self.hyperparameters,
            time_limit=self.time_limit,
            num_val_windows=self.num_val_windows,
            val_step_size=H,
            enable_ensemble=True,
        )
        self.leaderboard = self.predictor.leaderboard(silent=True)

    def predict(self, frame: pd.DataFrame, start: int) -> np.ndarray:
        n_ctx = int(self.years * 365.25 * 24)
        hist = to_ts_frame(frame.iloc[max(0, start - n_ctx) : start])
        fut = to_ts_frame(frame.iloc[start : start + H]).drop(columns="target")
        pred = self.predictor.predict(hist, known_covariates=fut)
        return pred["mean"].to_numpy(np.float64)

    def cleanup(self) -> None:
        shutil.rmtree(self.path, ignore_errors=True)
