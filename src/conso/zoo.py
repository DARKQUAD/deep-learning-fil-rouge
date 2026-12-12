"""Autres familles de modèles, sur le même protocole : TimesFM, Moirai, Nixtla et Darts.

- **TimesFM 3.0** (Google, Apache 2.0) et **Moirai 1.1** (Salesforce, poids CC BY-NC 4.0, usage non
  commercial) : modèles de fondation en zéro-shot, avec température et calendrier en covariables.
- **Nixtla** (open source, Apache 2.0) : ``neuralforecast`` (NHITS entraîné par pli, covariables du
  lendemain) et ``statsforecast`` (MSTL, double saisonnalité 24 h / 168 h, sans météo). TimeGPT, l'API
  payante de Nixtla, est exclue : elle consomme des crédits.
- **Darts** (Unit8, Apache 2.0) : TiDE entraîné par pli, covariables du lendemain.

Environnements : ``.venv-zoo`` (TimesFM, Nixtla, Darts) et ``.venv-moirai`` (uni2ts exige NumPy 1.26,
incompatible avec les autres), voir ``requirements-zoo.txt`` et ``requirements-moirai.txt``.
"""

from __future__ import annotations

import os
from functools import lru_cache

import numpy as np
import pandas as pd

from .features import CALENDAR_COLS, CITY_COLS, TARGET, TEMP_COLS, H
from .protocol import Forecaster

COVARIATES = TEMP_COLS + CALENDAR_COLS
COVARIATES_VILLES = TEMP_COLS + CITY_COLS + CALENDAR_COLS  # + températures des 8 villes


def _cov(frame: pd.DataFrame, lo: int, hi: int) -> np.ndarray:
    return frame[COVARIATES].iloc[lo:hi].to_numpy(dtype=np.float32)


# --- Modèles de fondation ------------------------------------------------------------------------------


@lru_cache(maxsize=2)
def _timesfm(model_id: str):
    import timesfm
    import torch

    return timesfm.TimesFM3Forecaster.from_pretrained(
        model_id, device="cuda" if torch.cuda.is_available() else "cpu"
    )


class TimesFMZeroShot(Forecaster):
    def __init__(
        self, model_id: str = "google/timesfm-3.0-pytorch", context_hours: int = 2048, covariates=True
    ):
        self.model_id, self.context_hours, self.use_covariates = model_id, context_hours, covariates
        self.name = "TimesFM-3.0 zéro-shot" + ("" if covariates else " sans covariables")

    def predict(self, frame: pd.DataFrame, start: int) -> np.ndarray:
        lo = max(0, start - self.context_hours)
        ctx = frame[TARGET].iloc[lo:start].to_numpy(dtype=np.float32)
        cov = _cov(frame, lo, start + H).T if self.use_covariates else None
        out = _timesfm(self.model_id).predict(ctx, H, past_future_covariates=cov)
        return np.asarray(out.forecast, dtype=float).ravel()[:H]


@lru_cache(maxsize=2)
def _moirai_module(model_id: str):
    from uni2ts.model.moirai import MoiraiModule

    return MoiraiModule.from_pretrained(model_id)


class MoiraiZeroShot(Forecaster):
    def __init__(
        self, model_id: str = "Salesforce/moirai-1.1-R-base", context_hours: int = 2048, samples: int = 100
    ):
        self.model_id, self.context_hours, self.samples = model_id, context_hours, samples
        self.name = f"{model_id.split('/')[-1]} zéro-shot"
        self.use_covariates = True

    def predict(self, frame: pd.DataFrame, start: int) -> np.ndarray:
        import torch
        from uni2ts.model.moirai import MoiraiForecast

        lo = max(0, start - self.context_hours)
        n = start - lo
        model = MoiraiForecast(
            module=_moirai_module(self.model_id),
            prediction_length=H,
            context_length=n,
            patch_size=32,
            num_samples=self.samples,
            target_dim=1,
            feat_dynamic_real_dim=len(COVARIATES),
            past_feat_dynamic_real_dim=0,
        )
        target = torch.tensor(frame[TARGET].iloc[lo:start].to_numpy(dtype=np.float32))[None, :, None]
        feat = torch.tensor(_cov(frame, lo, start + H))[None]
        observed = torch.ones_like(target, dtype=torch.bool)
        with torch.no_grad():
            samples = model(
                past_target=target,
                past_observed_target=observed,
                past_is_pad=torch.zeros(1, n, dtype=torch.bool),
                feat_dynamic_real=feat,
                observed_feat_dynamic_real=torch.ones_like(feat, dtype=torch.bool),
            )
        return np.median(samples[0].cpu().numpy(), axis=0).ravel()[:H]


# --- Nixtla ------------------------------------------------------------------------------------------


def _long(
    frame: pd.DataFrame, lo: int, hi: int, with_target: bool = True, cols: list[str] = COVARIATES
) -> pd.DataFrame:
    """Format long de Nixtla (unique_id, ds, y, covariables), horodatage UTC sans fuseau."""
    part = frame.iloc[lo:hi]
    df = pd.DataFrame({"unique_id": "france", "ds": part.index.tz_convert("UTC").tz_localize(None)})
    if with_target:
        df["y"] = part[TARGET].to_numpy(dtype=np.float32)
    for c in cols:
        df[c] = part[c].to_numpy(dtype=np.float32)
    return df


class NHITSForecaster(Forecaster):
    """NHITS (neuralforecast) : entraîné une fois par pli sur ``years`` ans, prévu chaque jour à minuit."""

    def __init__(self, years: float = 3.0, max_steps: int = 1500, seed: int = 0, villes: bool = False):
        self.years, self.max_steps, self.seed = years, max_steps, seed
        self.cols = COVARIATES_VILLES if villes else COVARIATES
        self.name = "NHITS (Nixtla neuralforecast)" + (" + villes" if villes else "")

    def fit(self, train: pd.DataFrame) -> None:
        from neuralforecast import NeuralForecast
        from neuralforecast.models import NHITS

        os.environ.setdefault("PL_DISABLE_FORK", "1")
        lo = max(0, len(train) - int(self.years * 8766))
        model = NHITS(
            h=H,
            input_size=168,
            futr_exog_list=self.cols,
            scaler_type="robust",
            max_steps=self.max_steps,
            val_check_steps=100,
            early_stop_patience_steps=3,
            learning_rate=1e-3,
            batch_size=64,
            random_seed=self.seed,
            enable_progress_bar=False,
            logger=False,
            enable_model_summary=False,
        )
        self.nf = NeuralForecast(models=[model], freq="h")
        self.nf.fit(df=_long(train, lo, len(train), cols=self.cols), val_size=7 * H)

    def predict(self, frame: pd.DataFrame, start: int) -> np.ndarray:
        hist = _long(frame, max(0, start - 24 * 30), start, cols=self.cols)
        fut = _long(frame, start, start + H, with_target=False, cols=self.cols)
        out = self.nf.predict(df=hist, futr_df=fut)
        return out["NHITS"].to_numpy(dtype=float)[:H]


class MSTLForecaster(Forecaster):
    """MSTL (statsforecast) : saisonnalités journalière et hebdomadaire, réestimé chaque jour (8 semaines)."""

    def __init__(self, weeks: int = 8):
        self.weeks = weeks
        self.name = "MSTL 24 h + 168 h (Nixtla statsforecast)"

    def predict(self, frame: pd.DataFrame, start: int) -> np.ndarray:
        from statsforecast.models import MSTL

        y = frame[TARGET].iloc[max(0, start - self.weeks * 168) : start].to_numpy(dtype=float)
        return np.asarray(MSTL(season_length=[24, 168]).forecast(y=y, h=H)["mean"], dtype=float)


# --- Darts -------------------------------------------------------------------------------------------


class TiDEForecaster(Forecaster):
    """TiDE (Darts) : encodeur dense, covariables du lendemain ; entraîné une fois par pli."""

    def __init__(self, years: float = 3.0, epochs: int = 15, seed: int = 0, villes: bool = False):
        self.years, self.epochs, self.seed = years, epochs, seed
        self.cols = COVARIATES_VILLES if villes else COVARIATES
        self.name = "TiDE (Darts)" + (" + villes" if villes else "")

    @staticmethod
    def _series(frame: pd.DataFrame, cols: list[str]):
        from darts import TimeSeries

        idx = pd.RangeIndex(len(frame))  # pas horaire régulier (les jours de 23/25 h sont gérés par position)
        return TimeSeries.from_dataframe(frame[cols].reset_index(drop=True).set_index(idx).astype(np.float32))

    def fit(self, train: pd.DataFrame) -> None:
        from darts.models import TiDEModel

        lo = max(0, len(train) - int(self.years * 8766))
        part = train.iloc[lo:]
        self.mu, self.sd = float(part[TARGET].mean()), float(part[TARGET].std())
        self.cmu, self.csd = part[self.cols].mean(), part[self.cols].std().replace(0, 1)
        y = self._series(((part[[TARGET]] - self.mu) / self.sd), [TARGET])
        c = self._series((part[self.cols] - self.cmu) / self.csd, self.cols)
        self.model = TiDEModel(
            input_chunk_length=168,
            output_chunk_length=H,
            n_epochs=self.epochs,
            batch_size=128,
            random_state=self.seed,
            pl_trainer_kwargs={"enable_progress_bar": False, "logger": False, "enable_model_summary": False},
        )
        self.model.fit(y, future_covariates=c, verbose=False)

    def predict(self, frame: pd.DataFrame, start: int) -> np.ndarray:
        part = frame.iloc[start - 168 : start + H]
        y = self._series((part[[TARGET]].iloc[:168] - self.mu) / self.sd, [TARGET])
        c = self._series((part[self.cols] - self.cmu) / self.csd, self.cols)
        out = self.model.predict(n=H, series=y, future_covariates=c, verbose=False)
        return out.values().ravel()[:H] * self.sd + self.mu
