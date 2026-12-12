"""Combinaisons de modèles choisies sans regarder le test.

Chaque méthode a des prévisions sur les plis dev 2023 et sur les plis test 2024 (mêmes heures pour
toutes). Trois familles de combinaisons :

- ``moyenne`` / ``médiane`` des *k* meilleures méthodes du dev ;
- ``sélection gloutonne`` (Caruana et al., 2004, celle d'AutoGluon) : on ajoute, avec remise, la
  méthode qui fait le plus baisser la MAE ; elle retient naturellement des modèles complémentaires
  (erreurs peu corrélées) plutôt que les seuls meilleurs ;
- ``poids optimisés`` : poids positifs de somme 1 qui minimisent la MAE.

Le choix de la combinaison se fait par **validation croisée sur les plis dev** (on ajuste sur trois
plis, on mesure sur le quatrième) pour ne pas récompenser le sur-ajustement ; la combinaison retenue
est ensuite ajustée sur tout le dev et appliquée **une seule fois** au test.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.optimize import minimize

from .protocol import Evaluation


def _mae(pred: np.ndarray, y: np.ndarray) -> float:
    return float(np.mean(np.abs(pred - y)))


@dataclass
class Combination:
    """Poids par méthode (somme 1) ou médiane d'un sous-ensemble."""

    name: str
    weights: dict[str, float]
    median: bool = False

    def apply(self, preds: dict[str, np.ndarray]) -> np.ndarray:
        if self.median:
            return np.median(np.stack([preds[n] for n in self.weights]), axis=0)
        return sum(w * preds[n] for n, w in self.weights.items())


def top_k(preds: dict, y: np.ndarray, k: int, median: bool = False) -> Combination:
    best = sorted(preds, key=lambda n: _mae(preds[n], y))[:k]
    return Combination(
        f"{'médiane' if median else 'moyenne'} des {k} meilleurs", {n: 1 / len(best) for n in best}, median
    )


def greedy(preds: dict, y: np.ndarray, rounds: int = 25) -> Combination:
    counts: dict[str, int] = {}
    current = np.zeros_like(y, dtype=np.float64)
    for r in range(1, rounds + 1):
        name = min(preds, key=lambda n: _mae((current * (r - 1) + preds[n]) / r, y))
        current = (current * (r - 1) + preds[name]) / r
        counts[name] = counts.get(name, 0) + 1
    return Combination("sélection gloutonne", {n: c / rounds for n, c in counts.items()})


def optimized(preds: dict, y: np.ndarray, max_models: int = 6) -> Combination:
    names = sorted(preds, key=lambda n: _mae(preds[n], y))[:max_models]
    stack = np.stack([preds[n].ravel() for n in names], axis=1)
    target = y.ravel()

    def loss(z: np.ndarray) -> float:  # paramétrage softmax : poids positifs de somme 1
        w = np.exp(z - z.max())
        return float(np.mean(np.abs(stack @ (w / w.sum()) - target)))

    res = minimize(loss, np.zeros(len(names)), method="Nelder-Mead", options={"maxiter": 4000, "xatol": 1e-4})
    w = np.exp(res.x - res.x.max())
    w /= w.sum()
    return Combination("poids optimisés", {n: float(v) for n, v in zip(names, w, strict=True) if v > 1e-3})


STRATEGIES: dict[str, Callable[[dict, np.ndarray], Combination]] = {
    **{f"moyenne top-{k}": (lambda p, y, k=k: top_k(p, y, k)) for k in (2, 3, 4, 5)},
    **{f"médiane top-{k}": (lambda p, y, k=k: top_k(p, y, k, median=True)) for k in (3, 5)},
    "sélection gloutonne": greedy,
    "poids optimisés": optimized,
}


def aligned(evals: list[Evaluation]) -> tuple[dict[str, np.ndarray], np.ndarray, np.ndarray]:
    """Prévisions par méthode sur les mêmes heures, vérité terrain et nom de pli par jour."""
    ref = evals[0]
    for e in evals[1:]:
        if not (np.array_equal(e.index, ref.index) and np.allclose(e.y_true, ref.y_true)):
            raise ValueError(f"{e.name} n'est pas aligné sur {ref.name}")
    return {e.name: e.y_pred for e in evals}, ref.y_true, np.array(ref.fold_names)


def cross_validate(preds: dict, y: np.ndarray, folds: np.ndarray) -> pd.DataFrame:
    """MAE de chaque stratégie, ajustée sur les autres plis dev et mesurée sur le pli laissé de côté."""
    rows = []
    for name, fit in STRATEGIES.items():
        k = name.rsplit("top-", 1)[-1]
        if k.isdigit() and int(k) > len(preds):  # « top-5 » sur 4 modèles = top-4 : doublon trompeur
            continue
        errs = []
        for f in np.unique(folds):
            tr, va = folds != f, folds == f
            comb = fit({n: p[tr] for n, p in preds.items()}, y[tr])
            errs.append(np.abs(comb.apply({n: p[va] for n, p in preds.items()}) - y[va]).ravel())
        rows.append({"stratégie": name, "MAE validation croisée dev": float(np.concatenate(errs).mean())})
    best_single = min(_mae(p, y) for p in preds.values())
    rows.append({"stratégie": "meilleur modèle seul", "MAE validation croisée dev": best_single})
    return pd.DataFrame(rows).set_index("stratégie").sort_values("MAE validation croisée dev")


def error_correlation(preds: dict, y: np.ndarray) -> pd.DataFrame:
    """Corrélation des erreurs : deux modèles peu corrélés se complètent bien dans un ensemble."""
    return pd.DataFrame({n: (p - y).ravel() for n, p in preds.items()}).corr()
