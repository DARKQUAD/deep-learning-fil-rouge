"""Correction quotidienne par l'erreur de la veille (idée des modèles adaptatifs d'EDF).

À minuit du jour J, la consommation réelle de J-1 est connue, et la prévision faite pour J-1 la veille
aussi : son erreur l'est donc. Une partie de cette erreur se répète le lendemain (météo mal captée,
comportement inhabituel, dérive lente). La prévision corrigée est

    p'(J, h) = p(J, h) + a · e(J-1, h) + b · moyenne_h e(J-1, ·)        avec e = réel - prévu,

où ``a`` reprend l'erreur heure par heure et ``b`` le biais moyen de la veille. ``a`` et ``b`` se
choisissent sur les plis dev seulement. Le premier jour de chaque pli n'a pas de prévision de la veille
dans nos résultats : il reste non corrigé, ce qui sous-estime légèrement le gain (mesure prudente).
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np
import pandas as pd

from .protocol import Evaluation, metrics

GRID = np.round(np.arange(0.0, 1.01, 0.1), 2)


def previous_errors(ev: Evaluation) -> np.ndarray:
    """Erreur (réel - prévu) de la veille pour chaque jour, NaN si la veille n'est pas disponible.

    La veille n'est utilisée que si elle se termine exactement une heure avant le jour prévu : aucune
    heure du jour prévu ne peut donc s'y glisser (jours de changement d'heure compris).
    """
    n = len(ev.y_true)
    idx = ev.index.tz_convert("UTC").to_numpy().reshape(n, -1)
    out = np.full_like(ev.y_true, np.nan, dtype=float)
    for i in range(1, n):
        same_fold = ev.fold_names[i] == ev.fold_names[i - 1]
        contiguous = (idx[i, 0] - idx[i - 1, -1]) == np.timedelta64(1, "h")
        if same_fold and contiguous:
            out[i] = ev.y_true[i - 1] - ev.y_pred[i - 1]
    return out


@dataclass(frozen=True)
class Correction:
    a: float
    b: float

    def apply(self, ev: Evaluation) -> np.ndarray:
        err = previous_errors(ev)
        has = ~np.isnan(err[:, 0])
        pred = ev.y_pred.astype(float).copy()
        pred[has] += self.a * err[has] + self.b * err[has].mean(axis=1, keepdims=True)
        return pred

    def corrected(self, ev: Evaluation, name: str | None = None) -> Evaluation:
        return replace(
            ev,
            name=name or f"{ev.name} + correction veille",
            y_pred=self.apply(ev),
            extra={**ev.extra, "correction_a": self.a, "correction_b": self.b},
        )


def fit(dev: Evaluation, grid: np.ndarray = GRID) -> tuple[Correction, pd.DataFrame]:
    """Choisit (a, b) qui minimise la MAE sur le dev ; renvoie aussi toute la grille."""
    rows = []
    for a in grid:
        for b in grid:
            if a + b > 1.0 + 1e-9:  # au-delà, on sur-corrige : on reprendrait plus que l'erreur entière
                continue
            c = Correction(float(a), float(b))
            rows.append({"a": c.a, "b": c.b, "MAE": metrics(dev.y_true, c.apply(dev))["MAE"]})
    table = pd.DataFrame(rows).sort_values("MAE").reset_index(drop=True)
    best = table.iloc[0]
    return Correction(float(best["a"]), float(best["b"])), table
