"""Fenêtrage et normalisation, en NumPy seul (partagé par l'entraînement et l'API ONNX).

Une entrée de réseau pour la journée qui commence à la position ``s`` :

- ``past`` (W, Fp) : les W heures précédentes, consommation normalisée en première colonne, puis les
  covariables passées ;
- ``fut`` (24, Ff) : les covariables connues à l'avance pour les 24 heures à prévoir.

La normalisation (moyenne, écart type) est calculée sur le train du pli seulement.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field

import numpy as np
import pandas as pd

from .features import CALENDAR_COLS, CITY_COLS, TARGET, TEMP_COLS, TEMP_EXTRA_COLS, VACANCES_COLS, H

FEATURE_SETS: dict[str, list[str]] = {
    "complet": TEMP_COLS + CALENDAR_COLS,
    "complet+villes": TEMP_COLS + CITY_COLS + CALENDAR_COLS,
    "sans_temperature": list(CALENDAR_COLS),
    "sans_calendrier": list(TEMP_COLS),
    # Contrat du service (atelier J4) : 168 h x 7 en entrée (consommation + ces 6 colonnes), 24 h x 6 pour
    # le lendemain. sin/cos « du jour » = jour de la semaine. C'est le jeu du modèle déployé.
    "contrat": ["temperature_c", "h_sin", "h_cos", "dow_sin", "dow_cos", "ferie"],
    # Contrat + variables déduites de la seule température reçue (degrés-jours, moyennes 24 h et 72 h) :
    # calculables par le service à partir des 168 + 24 heures du contrat.
    "contrat+temp": TEMP_COLS + ["h_sin", "h_cos", "dow_sin", "dow_cos", "ferie"],
    # Contrat + températures des 8 villes (le « lieu ») : demanderait d'élargir le contrat.
    "contrat+villes": TEMP_COLS + CITY_COLS + ["h_sin", "h_cos", "dow_sin", "dow_cos", "ferie"],
    # Jeu enrichi : température pondérée par la population et vacances scolaires (données dès fin 2017,
    # donc à utiliser avec au plus 5 ans d'historique pour les plis 2023-2024).
    "enrichi": TEMP_COLS + TEMP_EXTRA_COLS + CALENDAR_COLS + VACANCES_COLS,
    "enrichi+villes": TEMP_COLS + TEMP_EXTRA_COLS + CITY_COLS + CALENDAR_COLS + VACANCES_COLS,
    "tp3": ["temperature_c", "h_sin", "h_cos", "dow_sin", "dow_cos", "ferie"],
}


@dataclass
class Scaler:
    """Moyenne et écart type par colonne, sérialisables dans les métadonnées du modèle."""

    columns: list[str]
    mean: list[float]
    std: list[float]

    @classmethod
    def fit(cls, frame: pd.DataFrame, columns: list[str]) -> Scaler:
        values = frame[columns].to_numpy(np.float64)
        std = values.std(axis=0)
        std[std < 1e-6] = 1.0  # colonnes binaires rares ou constantes
        return cls(list(columns), values.mean(axis=0).tolist(), std.tolist())

    def transform(self, frame: pd.DataFrame, columns: list[str] | None = None) -> np.ndarray:
        cols = columns or self.columns
        pos = [self.columns.index(c) for c in cols]
        mean, std = np.asarray(self.mean)[pos], np.asarray(self.std)[pos]
        return ((frame[cols].to_numpy(np.float64) - mean) / std).astype(np.float32)

    def target_stats(self) -> tuple[float, float]:
        i = self.columns.index(TARGET)
        return self.mean[i], self.std[i]


@dataclass
class InputSpec:
    """Description des entrées d'un réseau ; enregistrée telle quelle dans les métadonnées ONNX."""

    window: int = 168
    covariates: list[str] = field(default_factory=lambda: list(FEATURE_SETS["complet"]))
    use_future: bool = True

    @property
    def past_cols(self) -> list[str]:
        return [TARGET, *self.covariates]

    @property
    def future_cols(self) -> list[str]:
        return list(self.covariates)

    def to_dict(self) -> dict:
        return asdict(self)


def build_day_inputs(
    frame: pd.DataFrame, start: int, spec: InputSpec, scaler: Scaler
) -> tuple[np.ndarray, np.ndarray]:
    """Entrées (1, W, Fp) et (1, 24, Ff) pour la journée qui commence à ``start``."""
    if start < spec.window:
        raise ValueError(f"historique insuffisant : {start} h < fenêtre de {spec.window} h")
    past_rows = frame.iloc[start - spec.window : start]
    fut_rows = frame.iloc[start : start + H]
    if len(fut_rows) != H:
        raise ValueError(f"il faut {H} heures de covariables futures, reçu {len(fut_rows)}")
    past = scaler.transform(past_rows, spec.past_cols)
    fut = scaler.transform(fut_rows, spec.future_cols)
    if not spec.use_future:
        fut = np.zeros_like(fut)
    if not (np.isfinite(past).all() and np.isfinite(fut).all()):
        raise ValueError("valeurs manquantes dans la fenêtre d'entrée")
    return past[None], fut[None]


def unscale_target(y_scaled: np.ndarray, scaler: Scaler) -> np.ndarray:
    mean, std = scaler.target_stats()
    return y_scaled * std + mean
