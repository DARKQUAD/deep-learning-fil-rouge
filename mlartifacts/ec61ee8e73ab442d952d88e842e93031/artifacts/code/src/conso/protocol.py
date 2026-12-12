"""Protocole commun d'évaluation : plis mensuels walk-forward, prévision de 24 h à minuit.

Règle fixée AVANT toute mesure (fiche projet) : pour le pli du mois m, on entraîne sur tout ce qui
précède le 1er du mois, puis on prévoit les sept premiers jours, jour par jour, à minuit, avec tout
l'historique connu à ce moment-là. Métrique principale : MAE en MW sur les 2 016 heures des douze
plis de 2024 ; RMSE et MAPE en complément. Les réglages se choisissent sur des plis de 2023 (dev),
jamais sur 2024 (test).

La fuite du futur est rendue impossible par construction : ``fit`` reçoit une copie des lignes
antérieures au pli, et ``predict`` une copie où la consommation des heures à prévoir est masquée
(NaN). Les covariables de ces heures (température prévue, calendrier) restent visibles.
"""

from __future__ import annotations

import json
import time
from abc import ABC, abstractmethod
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from .features import CITY_COLS, RAW_TEMP_COLS, TARGET, TZ, H, temperature_features

TEST_YEAR = 2024
DEV_YEAR = 2023
DEV_MONTHS = (2, 5, 8, 11)  # quatre plis de développement, un par saison
N_DAYS = 7


@dataclass
class Fold:
    """Un pli : fin du train (position exclue) et positions des minuits des jours à prévoir."""

    year: int
    month: int
    train_end: int
    day_starts: list[int]

    @property
    def name(self) -> str:
        return f"{self.year}-{self.month:02d}"


def make_folds(
    index: pd.DatetimeIndex, year: int = TEST_YEAR, months: Iterable[int] = range(1, 13), n_days: int = N_DAYS
) -> list[Fold]:
    """Plis mensuels : train = tout ce qui précède le 1er du mois, test = ses ``n_days`` premiers jours."""
    folds = []
    for m in months:
        starts = []
        for d in range(1, n_days + 1):
            ts = pd.Timestamp(year=year, month=m, day=d, tz=TZ)
            pos = index.get_indexer([ts])[0]
            if pos < 0:
                raise ValueError(f"minuit du {ts.date()} absent de l'index")
            starts.append(int(pos))
        folds.append(Fold(year, m, starts[0], starts))
    return folds


def test_folds(index: pd.DatetimeIndex) -> list[Fold]:
    """Les douze plis du protocole (2024)."""
    return make_folds(index, TEST_YEAR, range(1, 13))


def dev_folds(index: pd.DatetimeIndex) -> list[Fold]:
    """Plis de développement (2023) pour choisir les réglages sans toucher au test."""
    return make_folds(index, DEV_YEAR, DEV_MONTHS)


def metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    """MAE et RMSE en MW, MAPE en %."""
    y_true, y_pred = np.asarray(y_true, float).ravel(), np.asarray(y_pred, float).ravel()
    if y_true.shape != y_pred.shape:
        raise ValueError(f"formes différentes : {y_true.shape} vs {y_pred.shape}")
    if not np.isfinite(y_pred).all():
        raise ValueError("prévision non finie")
    err = y_pred - y_true
    return {
        "MAE": float(np.mean(np.abs(err))),
        "RMSE": float(np.sqrt(np.mean(err**2))),
        "MAPE": float(100 * np.mean(np.abs(err) / np.abs(y_true))),
        "biais": float(np.mean(err)),
    }


class Forecaster(ABC):
    """Interface commune à toutes les méthodes (baselines, SARIMAX, réseaux, AutoGluon)."""

    name: str = "forecaster"

    def fit(self, train: pd.DataFrame) -> None:  # noqa: B027 - les baselines n'apprennent rien
        """Apprend sur ``train`` (lignes strictement antérieures au pli)."""

    @abstractmethod
    def predict(self, frame: pd.DataFrame, start: int) -> np.ndarray:
        """Prévoit les 24 h commençant à la position ``start``.

        ``frame`` s'arrête à ``start + 24`` et sa consommation est NaN à partir de ``start``.
        """

    def predict_many(
        self, frame: pd.DataFrame, starts: Sequence[int], weather: pd.DataFrame | None = None
    ) -> np.ndarray:
        """Prévoit plusieurs journées ; le masquage est refait pour chaque journée."""
        return np.stack([self.predict(masked_upto(frame, s, weather), s) for s in starts])


def masked_upto(frame: pd.DataFrame, start: int, weather: pd.DataFrame | None = None) -> pd.DataFrame:
    """Copie de ``frame`` jusqu'à ``start + H`` avec la cible des heures à prévoir masquée.

    Avec ``weather`` (températures prévues la veille, voir ``scripts/telecharger_meteo_prevue.py``), les
    températures des heures à prévoir sont remplacées par leur prévision : on mesure alors le modèle
    dans les conditions réelles, sans connaître la météo à l'avance.
    """
    out = frame.iloc[: start + H].copy()
    out.iloc[start:, out.columns.get_loc(TARGET)] = np.nan
    if weather is not None:
        use_forecast_weather(out, start, weather)
    return out


BIAS_DAYS = 30  # recalage de la prévision météo : écart moyen prévu - observé sur les 30 jours passés


def use_forecast_weather(out: pd.DataFrame, start: int, weather: pd.DataFrame) -> bool:
    """Remplace, en place, les températures des 24 heures à prévoir par la prévision recalée.

    Le biais de chaque ville (prévu - observé) est estimé sur les ``BIAS_DAYS`` jours précédant ``start``,
    donc uniquement avec ce qui est connu à minuit. Renvoie False (température observée conservée) si la
    prévision manque pour ce jour.
    """
    cols = [c for c in RAW_TEMP_COLS if c in out.columns and c in weather.columns]
    utc = out.index.tz_convert("UTC")
    fc_day = weather.reindex(utc[start : start + H])[cols]
    if fc_day.isna().any().any():
        return False
    past = slice(max(0, start - BIAS_DAYS * H), start)
    diff = weather.reindex(utc[past])[cols].to_numpy() - out.iloc[past][cols].to_numpy()
    bias = np.nan_to_num(np.nanmean(diff, axis=0)) if np.isfinite(diff).any() else np.zeros(len(cols))
    lo = max(0, start - 72)  # 72 h d'historique : moyennes glissantes exactes
    raw = out.iloc[lo : start + H][cols].astype(float).copy()
    raw.iloc[-H:] = fc_day.to_numpy() - bias
    city = [c for c in CITY_COLS if c in cols]
    if len(city) == len(CITY_COLS):
        raw["temperature_c"] = raw[city].mean(axis=1)
    feats = temperature_features(raw).iloc[-H:]
    keep = [c for c in feats.columns if c in out.columns]
    out.iloc[start:, [out.columns.get_loc(c) for c in keep]] = feats[keep].to_numpy()
    return True


def load_weather_forecast(path: str | Path | None = None) -> pd.DataFrame:
    """Températures prévues la veille (index UTC), produites par ``scripts/telecharger_meteo_prevue.py``."""
    path = Path(path or Path(__file__).resolve().parents[2] / "data" / "meteo_prevue_j1.csv")
    df = pd.read_csv(path, index_col=0)
    df.index = pd.DatetimeIndex(pd.to_datetime(df.index, utc=True), name="datetime")
    return df


@dataclass
class Evaluation:
    """Prévisions d'une méthode sur un ensemble de plis, alignées heure par heure."""

    name: str
    index: pd.DatetimeIndex
    y_true: np.ndarray  # (n_jours, 24)
    y_pred: np.ndarray  # (n_jours, 24)
    fold_names: list[str]
    fit_seconds: float = 0.0
    extra: dict = field(default_factory=dict)

    @property
    def scores(self) -> dict[str, float]:
        return metrics(self.y_true, self.y_pred)

    def scores_by_fold(self) -> pd.Series:
        names = np.repeat(self.fold_names, H)
        err = np.abs(self.y_pred - self.y_true).ravel()
        return pd.Series(err).groupby(names).mean().rename(self.name)

    def to_frame(self) -> pd.DataFrame:
        return pd.DataFrame(
            {
                "datetime": self.index.astype(str),
                "pli": np.repeat(self.fold_names, H),
                "y_true": self.y_true.ravel(),
                "y_pred": self.y_pred.ravel(),
            }
        )

    def save(self, directory: str | Path) -> Path:
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        path = directory / f"{slug(self.name)}.csv"
        self.to_frame().to_csv(path, index=False)
        meta = {"name": self.name, **self.scores, "fit_seconds": self.fit_seconds, **self.extra}
        (directory / f"{slug(self.name)}.json").write_text(
            json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        return path


def slug(name: str) -> str:
    keep = "".join(c if c.isalnum() else "_" for c in name.lower())
    return "_".join(p for p in keep.split("_") if p)


def load_evaluation(path: str | Path) -> Evaluation:
    """Relit une évaluation sauvegardée par :meth:`Evaluation.save`."""
    path = Path(path)
    df = pd.read_csv(path)
    meta = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
    idx = pd.DatetimeIndex(pd.to_datetime(df["datetime"], utc=True).dt.tz_convert(TZ))
    folds = list(df["pli"].to_numpy()[::H])
    return Evaluation(
        meta["name"],
        idx,
        df["y_true"].to_numpy().reshape(-1, H),
        df["y_pred"].to_numpy().reshape(-1, H),
        folds,
        meta.get("fit_seconds", 0.0),
    )


def evaluate(
    make_model: Callable[[Fold], Forecaster],
    frame: pd.DataFrame,
    folds: Sequence[Fold],
    name: str | None = None,
    verbose: bool = True,
    on_fold: Callable[[Fold, Forecaster], None] | None = None,
    weather: pd.DataFrame | None = None,
) -> Evaluation:
    """Évalue une méthode sur des plis : un ``fit`` par pli, puis une prévision par jour à minuit.

    ``make_model(fold)`` est appelé à chaque pli et renvoie un :class:`Forecaster` neuf ;
    ``on_fold(fold, model)`` permet de récupérer ce qu'a appris le modèle (courbes, classement).
    ``weather`` : températures prévues la veille, utilisées à la place des observées pour les heures à
    prévoir (l'entraînement, lui, garde les observées).
    """
    y_true, y_pred, idx, fold_names = [], [], [], []
    fit_s = 0.0
    label = name
    for fold in folds:
        model = make_model(fold)
        label = name or model.name
        t0 = time.perf_counter()
        model.fit(frame.iloc[: fold.train_end].copy())
        fit_s += time.perf_counter() - t0
        preds = (
            model.predict_many(frame, fold.day_starts)
            if weather is None
            else model.predict_many(frame, fold.day_starts, weather)
        )
        if on_fold is not None:
            on_fold(fold, model)
        if hasattr(model, "cleanup"):
            model.cleanup()  # modèles AutoGluon : libère le disque après chaque pli
        assert preds.shape == (len(fold.day_starts), H), preds.shape
        if not np.isfinite(preds).all():
            raise ValueError(f"{label} : prévision non finie sur le pli {fold.name} (cible masquée lue ?)")
        for s, p in zip(fold.day_starts, preds, strict=True):
            y_true.append(frame[TARGET].to_numpy()[s : s + H])
            y_pred.append(p)
            idx.append(frame.index[s : s + H])
            fold_names.append(fold.name)
        if verbose:
            err = np.mean(np.abs(np.array(y_pred[-len(preds) :]) - np.array(y_true[-len(preds) :])))
            print(f"  {label:<32} pli {fold.name} : MAE {err:7.0f} MW")
    ev = Evaluation(
        label or "methode",
        pd.DatetimeIndex(np.concatenate([i.to_numpy() for i in idx])).tz_convert(TZ),
        np.array(y_true),
        np.array(y_pred),
        fold_names,
        fit_s,
    )
    if verbose:
        s = ev.scores
        print(f"{ev.name:<34} MAE {s['MAE']:7.0f} MW | RMSE {s['RMSE']:7.0f} | MAPE {s['MAPE']:5.2f} %")
    return ev


def score_table(evals: Sequence[Evaluation]) -> pd.DataFrame:
    """Tableau unique : une ligne par méthode, triée par MAE."""
    rows = [{"méthode": e.name, **e.scores, "durée fit (s)": e.fit_seconds} for e in evals]
    return pd.DataFrame(rows).set_index("méthode").sort_values("MAE")


def load_all(directory: str | Path) -> list[Evaluation]:
    """Toutes les évaluations sauvegardées dans un dossier (``results/test``, ``results/dev``…)."""
    paths = sorted(Path(directory).glob("*.csv"))
    return [load_evaluation(p) for p in paths if p.with_suffix(".json").exists()]
